{
  description = "Self-improving dynamic model router and /limits tracker plugins for Hermes Agent";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    devenv.url = "github:cachix/devenv";
    devenv.inputs.nixpkgs.follows = "nixpkgs";
    devenv-root = {
      url = "file+file:///dev/null";
      flake = false;
    };
  };

  outputs =
    inputs@{
      self,
      nixpkgs,
      devenv,
      devenv-root,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      mkSmartRouter =
        pkgs:
        pkgs.stdenvNoCC.mkDerivation {
          pname = "smart-router";
          version = self.shortRev or self.dirtyShortRev or "0.1.0";
          src = "${self}/smart_router";
          dontBuild = true;
          dontFixup = true;
          installPhase = ''
            runHook preInstall
            mkdir -p "$out"
            cp -r . "$out/"
            rm -rf "$out/__pycache__" "$out/tests/__pycache__"
            runHook postInstall
          '';
        };

      mkSmartRouterUi =
        pkgs:
        pkgs.stdenvNoCC.mkDerivation {
          pname = "smart-router-ui";
          version = self.shortRev or self.dirtyShortRev or "0.1.0";
          src = "${self}/smart_router_ui";
          dontBuild = true;
          dontFixup = true;
          installPhase = ''
            runHook preInstall
            mkdir -p "$out"
            cp -r . "$out/"
            rm -rf "$out/__pycache__"
            runHook postInstall
          '';
        };
    in
    {
      packages = forAllSystems (pkgs: rec {
        smart-router = mkSmartRouter pkgs;
        smart-router-ui = mkSmartRouterUi pkgs;
        default = smart-router;
      });

      overlays.default = final: prev: {
        smart-router = mkSmartRouter final;
        smart-router-ui = mkSmartRouterUi final;
        hermes-plugins = (prev.hermes-plugins or { }) // {
          smart-router = mkSmartRouter final;
          smart-router-ui = mkSmartRouterUi final;
        };
      };

      devShells = forAllSystems (pkgs: {
        default = devenv.lib.mkShell {
          inherit inputs pkgs;
          modules = [
            {
              devenv.root =
                let
                  content = builtins.readFile devenv-root.outPath;
                in
                pkgs.lib.mkIf (content != "") content;
            }
            ./devenv.nix
          ];
        };
      });
    };
}
