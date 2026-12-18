{
  harbor-meta,
  harbor-rs,
  harbor-py,
  rustfmtPackage,
}: _: {
  projectRootFile = "flake.nix";
  imports = [
    harbor-meta.treefmtModules.nix
    harbor-meta.treefmtModules.toml
    harbor-rs.treefmtModules.rust
    harbor-py.treefmtModules.python
  ];
  programs.rustfmt = {
    edition = "2024";
    package = rustfmtPackage;
  };
}
