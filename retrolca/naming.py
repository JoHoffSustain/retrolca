import hashlib
import json
import logging
import socket
import sqlite3
from dataclasses import asdict, dataclass
from os import PathLike
from typing import Any, Protocol, override

import cirpy

log = logging.getLogger(__name__)


@dataclass
class NamingInfo:
    name: str
    smiles: str
    formula: str | None
    inchi: str | None
    inchi_key: str | None
    # CAS registry numbers; `None` means not looked up yet, an empty list
    # that the lookup did not return any CAS number
    cas: list[str] | None = None


class NamingService(Protocol):
    id: str

    def get_info(self, smiles: str) -> NamingInfo | None: ...

    def get_name(self, smiles: str) -> str:
        """Returns the name for the given SMILES code.

        It returns the SMILES code if the lookup did not return a result.
        """
        info = self.get_info(smiles)
        return info.name if info else smiles


class CIR(NamingService):
    """The Chemical Identifier Resolver as a naming service.

    The service is called over the network, so it can be slow, time out or
    be unreachable. None is returned then, and the builder uses the SMILES
    code as the name of the chemical, instead of the build failing. The
    timeout is in seconds and applies to each request; None leaves the
    timeout of the environment in place.
    """

    def __init__(self, timeout: float | None = 20.0):
        self.id = "CIR"
        self.timeout = timeout

    @override
    def get_info(self, smiles: str) -> NamingInfo | None:
        previous = socket.getdefaulttimeout()
        if self.timeout:
            socket.setdefaulttimeout(self.timeout)
        try:
            mol = cirpy.Molecule(smiles)
            if not mol or not isinstance(mol.iupac_name, str):
                return None
            return NamingInfo(
                name=mol.iupac_name.lower() if mol.iupac_name else smiles,
                smiles=smiles,
                formula=_str(mol.formula),
                inchi=_str(mol.stdinchi),
                inchi_key=_str(mol.stdinchikey),
                cas=_cas_list(mol),
            )
        except Exception as e:
            log.warning(
                "The naming service could not be reached for SMILES=%s: "
                "%s; the SMILES code is used as the name",
                smiles,
                e,
            )
            return None
        finally:
            if self.timeout:
                socket.setdefaulttimeout(previous)


class NoNaming(NamingService):
    """A naming service that looks nothing up.

    Every chemical is then named by its SMILES code and the build needs no
    network at all. This is for a run that generates many variants of a
    route, of which most are deleted again: looking a name up costs a
    request per chemical and the builder asks for one for every reactant
    and product of every process it writes, so the lookups of a large run
    take longer than the retrosynthesis itself.

    The names are filled in afterwards, over the routes that are kept,
    with `retrolca.renaming.name_smiles_named_flows`.
    """

    def __init__(self):
        self.id = "none"

    @override
    def get_info(self, smiles: str) -> NamingInfo | None:
        return None


def _cas_list(mol: cirpy.Molecule) -> list[str]:
    try:
        cas = mol.cas
    except Exception:
        return []
    if isinstance(cas, str):
        return [cas]
    if isinstance(cas, list):
        return [c for c in cas if isinstance(c, str)]
    return []


def _str(v: Any) -> str | None:
    if isinstance(v, str):
        return v
    else:
        return None


class CachingNamingService(NamingService):
    """Caches the answers of a naming service in an SQLite database.

    An answer is kept between runs. A lookup that returned nothing is kept
    for the session only: a chemical that the service does not know would
    otherwise be asked for again in every process it appears in, while a
    service that was unreachable is asked again in the next run.
    """

    def __init__(self, path: str | PathLike, service: NamingService):
        self.service = service
        # what was already resolved in this session, a lookup that
        # returned nothing included
        self.__session: dict[str, NamingInfo | None] = {}
        self.id = f"{service.id}/cached"
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tbl_naming_infos (
                cache_key TEXT PRIMARY KEY,
                info_json TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    @override
    def get_info(self, smiles: str) -> NamingInfo | None:
        key = self.__key_of(smiles)
        if key in self.__session:
            return self.__session[key]

        cached = self.__lookup(key)
        if cached and cached.smiles != smiles:
            cached = None
        # entries cached before CAS numbers were collected are looked up again
        if cached and cached.cas is not None:
            return self.__remember(key, cached)

        info = self.service.get_info(smiles)
        if not info:
            return self.__remember(key, cached)

        self.__store(key, info)
        return self.__remember(key, info)

    def __remember(
        self, key: str, info: NamingInfo | None
    ) -> NamingInfo | None:
        self.__session[key] = info
        return info

    def close(self):
        self.conn.close()
        close = getattr(self.service, "close", None)
        if callable(close):
            close()

    def __key_of(self, smiles: str) -> str:
        raw = f"{self.service.id}||{smiles}".encode("utf-8")
        return hashlib.blake2b(raw, digest_size=32).hexdigest()

    def __lookup(self, key: str) -> NamingInfo | None:
        row = self.conn.execute(
            "SELECT info_json FROM tbl_naming_infos WHERE cache_key = ?",
            (key,),
        ).fetchone()
        if not row:
            return None

        try:
            data = json.loads(row[0])
        except (TypeError, json.JSONDecodeError):
            return None

        if not isinstance(data, dict):
            return None
        try:
            return NamingInfo(**data)
        except TypeError:
            return None

    def __store(self, key: str, info: NamingInfo):
        payload = json.dumps(asdict(info), separators=(",", ":"))
        self.conn.execute(
            """
            INSERT INTO tbl_naming_infos (cache_key, info_json)
            VALUES (?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET info_json = excluded.info_json
            """,
            (key, payload),
        )
        self.conn.commit()
