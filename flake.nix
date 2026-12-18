{
  description = "Baton · GPUI finishing room";
  inputs = {
    harbor.url = "git+https://github.com/caniko/harbor.git?ref=feat/harbor-monorepo-components&rev=3f7aeb91a4494e195bac665cf3e76b4de8c322d7&submodules=1";
    nixpkgs.follows = "harbor/nixpkgs";
  };
  outputs = {
    harbor,
    nixpkgs,
    ...
  }: let
    system = "x86_64-linux";
    pkgs = nixpkgs.legacyPackages.${system};
    inherit (pkgs) lib;
    inherit (harbor.lib) rust;
    inherit
      (rust.mkToolchain {
        inherit pkgs;
        toolchainProfile = "nightly";
        targets = ["wasm32-unknown-unknown"];
      })
      craneLib
      rustToolchain
      ;
    treefmt = harbor.inputs.treefmt-nix.lib.evalModule pkgs (import ./nix/treefmt.nix {
      harbor-meta.treefmtModules = {
        nix = harbor.treefmtModules.core-nix;
        toml = harbor.treefmtModules.core-toml;
      };
      harbor-rs.treefmtModules.rust = harbor.treefmtModules.rust-rust;
      harbor-py.treefmtModules.python = harbor.treefmtModules.python-python;
      rustfmtPackage = rustToolchain;
    });
    baton-cuda = pkgs.callPackage ./nix/baton-cuda {};
    bindgen =
      (rust.resolveWasmBindgenCli {
        inherit pkgs lib;
        cargoLock = ./ui/Cargo.lock;
      }).package;
    deps = with pkgs; [wayland libxkbcommon fontconfig vulkan-loader gst_all_1.gstreamer gst_all_1.gst-plugins-base];
    plugins = with pkgs.gst_all_1; [gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad];
    runtime = lib.makeLibraryPath deps;
    gst = lib.makeSearchPath "lib/gstreamer-1.0" (map lib.getLib plugins);
    src = lib.fileset.toSource {
      root = ./ui;
      fileset = lib.fileset.unions [./ui/Cargo.toml ./ui/Cargo.lock ./ui/src ./ui/assets ./ui/index.html ./ui/Trunk.toml];
    };
    native = {
      inherit src;
      pname = "baton-wayland";
      nativeBuildInputs = [pkgs.pkg-config pkgs.makeWrapper];
      buildInputs = deps;
      strictDeps = true;
    };
    baton-wayland = craneLib.buildPackage (native
      // {
        cargoArtifacts = craneLib.buildDepsOnly native;
        postInstall = ''
          # Check the proxy playback chain without plugins from the build environment.
          (
            export GST_PLUGIN_PATH_1_0="" GST_PLUGIN_SYSTEM_PATH_1_0=${gst}
            for element in playbin queue souphttpsrc matroskademux vp9dec opusdec appsink autoaudiosink; do
              ${lib.getExe' pkgs.gst_all_1.gstreamer "gst-inspect-1.0"} "$element" >/dev/null
            done
          )
          wrapProgram $out/bin/baton --prefix LD_LIBRARY_PATH : ${runtime} --prefix GST_PLUGIN_SYSTEM_PATH_1_0 : ${gst}
        '';
      });
    baton-web = craneLib.buildTrunkPackage {
      inherit src;
      pname = "baton-web";
      wasm-bindgen-cli = bindgen;
    };
  in {
    formatter.${system} = treefmt.config.build.wrapper;
    packages.${system} = {
      inherit baton-wayland baton-web baton-cuda;
      default = baton-wayland;
    };
    checks.${system} = {inherit baton-wayland baton-web baton-cuda;};
    devShells.${system}.default =
      (rust.mkDevShells {
        inherit pkgs craneLib;
        cross = rust.mkCross {inherit pkgs system;};
        pkgConfigDeps = deps;
        packages = [pkgs.trunk bindgen] ++ plugins;
        extraEnv = {
          LD_LIBRARY_PATH = runtime;
          GST_PLUGIN_SYSTEM_PATH_1_0 = gst;
        };
        opencodeLsp.enable = false;
      }).default;
  };
}
