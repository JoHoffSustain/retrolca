from pathlib import Path

import retrolca as r

# The cache of the answers. It is kept outside the project folder, so
# that it is not committed and so that it survives a fresh checkout.
CACHE = Path.home() / ".retrolca/reactions.db"


def main():
    root = Path(__file__).parent.parent

    login = r.AskcosLogin.from_file(root / "auth/remote-askcos.json")
    tool = r.AskcosClient(login, model=r.AskcosModel.PISTACHIO)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    caching_tool = r.CachingRetroTool(CACHE, tool)

    reactions, err = caching_tool.expand("CCCCN1CCCC1=O")
    if err or not reactions:
        print("Query failed: ", err)
        return

    for rc in reactions:
        print(f"score: {rc.score} feasibility:{rc.feasibility} :: {rc.smiles}")

    caching_tool.close()


if __name__ == "__main__":
    main()
