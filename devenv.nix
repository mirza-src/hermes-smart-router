{ pkgs, ... }:
{
  languages.python.enable = true;

  packages = [
    (pkgs.python3.withPackages (ps: [
      ps.httpx
      ps.openai
      ps.pyyaml
    ]))
    pkgs.sqlite
  ];

  scripts.test.exec = "python3 smart_router/tests/test_smart_router.py -v";
}
