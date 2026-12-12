# Vendored wheel set for the Intel XPU PyTorch build.
#
# nixpkgs does not (as of this writing) carry a torch-xpu build, so the
# torch / torchvision / triton-xpu wheels plus the Intel oneAPI / SYCL
# runtime libraries are pulled directly from PyTorch's XPU index.
#
# Each entry has:
#   * a fixed URL (download-r2.pytorch.org for torch / triton, PyPI for the
#     intel-* runtimes — that's where pip resolves them from)
#   * a placeholder `lib.fakeHash`, replaced by running
#     ``./scripts/seed-wheel-hashes.sh`` once (writes the right
#     ``sha256-…`` strings in-place).
#
# Re-pin for newer torch / Intel oneAPI versions by editing the URLs +
# running the script again.
#
# Layout note (why all wheels are combined into one derivation):
# ----------------------------------------------------------------
# The upstream torch+xpu wheel was built with ``auditwheel repair`` and
# its libraries carry RPATHs like
#   ``$ORIGIN/../../../..``     (libtorch_xpu.so)
#   ``$ORIGIN``                  (libsycl.so.8)
# i.e. they expect every wheel in the set to be unpacked into a single
# ``<prefix>`` tree:
#   <prefix>/lib/python3.X/site-packages/torch/lib/libtorch_xpu.so
#   <prefix>/lib/libsycl.so.8           (from intel-sycl-rt's
#                                        ``.data/data/lib/`` scheme)
# A normal ``pip install`` produces exactly that layout because all the
# wheels land in the same venv. Nix's default ``buildPythonPackage`` per
# wheel breaks the assumption — each wheel gets its own store path, so
# torch's ``$ORIGIN/../../../..`` resolves into torch's own store, where
# ``libsycl.so.8`` is nowhere to be found, and ``import torch`` dies with
# ``ImportError: libsycl.so.8: cannot open shared object file``.
#
# Fix: unpack the entire wheel set into one derivation honoring the
# ``*.data/{purelib,platlib,data,scripts,headers}/`` scheme, then run
# ``autoPatchelfHook`` to fix RPATHs for system libs (libstdc++,
# libgcc_s, libc, libm, libdl, libpthread). The upstream ``$ORIGIN``
# relative RPATHs are preserved (auto-patchelf augments, doesn't
# replace), so the in-tree cross-package lookups keep working.
{ python
, fetchurl
, lib
, stdenv
, autoPatchelfHook
, unzip
, zlib
}:

# torch+xpu pulls a small set of pure-python deps via its wheel metadata
# (sympy, networkx, jinja2, filelock, typing-extensions, fsspec,
# setuptools). pip would normally install those automatically; nix
# bypasses pip's metadata so we wire them in explicitly as
# ``propagatedBuildInputs`` of the combined runtime — that's enough for
# ``python.withPackages`` to pull them into the final env. Numpy /
# pillow (torchvision's deps) are already declared in package.nix.

let
  fakeHash = lib.fakeHash;
  sitePackagesRel = python.sitePackages;

  wheels = [
    # ---- Intel oneAPI / SYCL runtime ----
    {
      name = "intel_cmplr_lib_rt";
      url = "https://files.pythonhosted.org/packages/1c/8c/9f5dfc4f9f29c5c2be75d602523535a83d371a0e2de405561f56e4661e64/intel_cmplr_lib_rt-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-8NJhD6/Lu1tP4NeIPN+wQNrB1P0Er5K6Xgg86gs2TEA=";
    }
    {
      name = "intel_cmplr_lib_ur";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    }
    {
      name = "intel_cmplr_lic_rt";
      url = "https://files.pythonhosted.org/packages/31/dd/7afec68515fe515885ab9fb7af50211306b3655e7b55eecec38149d93f5c/intel_cmplr_lic_rt-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-ZNhhp06Alvc1xdvfZ70K0YWM/CYFEkBUQllkoww6u0o=";
    }
    {
      name = "intel_opencl_rt";
      url = "https://files.pythonhosted.org/packages/3f/fd/4264085f9b0cfc0d84c151ffdfb78aa3ade227cd35d14b9a8fae6a08e123/intel_opencl_rt-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-xsnjOc4YZdWOVwAFQavSUT25R2v0irzBFrfP0Nz7c3c=";
    }
    {
      name = "intel_openmp";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    }
    {
      name = "intel_pti";
      url = "https://files.pythonhosted.org/packages/2d/28/c11373a7c993a08736629fb6790ba87a23a2cb44a825133c7b2eac860992/intel_pti-1.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-IAblW9/8Djfwyfto/vjz5Pht0AF5a84e7GgzLXmcje4=";
    }
    {
      name = "intel_sycl_rt";
      url = "https://files.pythonhosted.org/packages/bb/6d/542cff41518332964d16605a71e4fb55ad0900de5c00f9112b2079ef02cb/intel_sycl_rt-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-tgGBlgSQLgsafpxOSpkzIJbPUmNObCxAfwO0LwjfC7A=";
    }
    {
      name = "mkl";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    }
    {
      name = "oneccl";
      url = "https://files.pythonhosted.org/packages/c4/07/6095522daaf23a24dafc4f32d4765da185d2340e6ab129fddc5b78897ddd/oneccl-2022.2.3-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-lujitczAidipw8lE20TDFF3HjiUoIhGw0NXpDDpwO7E=";
    }
    {
      name = "oneccl_devel";
      url = "https://files.pythonhosted.org/packages/f8/c0/49a8922763159ea2f0b4e797de21df2fc3f32e1186af8b593118e13d1bbe/oneccl_devel-2022.2.3-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-0/9Sp9z3oG+OjfCWulae20PRU7uqUSuXsygRAYLCoO8=";
    }
    {
      name = "onemkl_license";
      url = "https://files.pythonhosted.org/packages/e3/ef/8437c187319e779a76f4dbb468a1863d729297d79a1b5f44b10a58c96ec2/onemkl_license-2026.1.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-Of2ClkivksngPCK6Io8HF02Cmqov48X2zXBzuOuKmAU=";
    }
    {
      name = "onemkl_sycl_blas";
      url = "https://files.pythonhosted.org/packages/0a/76/7707f6b7a649b5b9639f0d83772d5df184ce31dd9de763ddce4635194504/onemkl_sycl_blas-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-wZgNkfKEBKf7ksjxKVOME/PyTZ5WNIrCqX1jNdlXEl8=";
    }
    {
      name = "onemkl_sycl_dft";
      url = "https://files.pythonhosted.org/packages/a7/41/75580615b48722ff97695f60034cb27594638a3515723c87dbc6db73fe93/onemkl_sycl_dft-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-EfKhHzXxKgHVvudsLvbduYbWnIC+/t1qJoCNiJ2C8Es=";
    }
    {
      name = "onemkl_sycl_lapack";
      url = "https://files.pythonhosted.org/packages/22/df/06d4e2e4a0b6a5787b6fcfd863aeb9c9d9bb7333de9388448ee0cc0cd9b4/onemkl_sycl_lapack-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-g4F0fvRIb8iCtxMISxrfg6DlUovDNczX/pxHmhfWU7w=";
    }
    {
      name = "onemkl_sycl_rng";
      url = "https://files.pythonhosted.org/packages/4b/97/3c06c7afe1d850cf80f41b7784aa902f8230237c57b42831a6a77994da50/onemkl_sycl_rng-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-DGojHn9cS3EzuOuJVBF8i4el/zbhMtIy9B3av+iwJNk=";
    }
    {
      name = "onemkl_sycl_sparse";
      url = "https://files.pythonhosted.org/packages/f3/49/7ea15e6d3d0782bb75dc24018f626709684af4af0487ed42b04f2c42f583/onemkl_sycl_sparse-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-3T5WX3EjYcdKnux2VrJP3+xhDO1PCKl2zYmi+016F4A=";
    }
    {
      name = "impi_rt";
      url = "https://files.pythonhosted.org/packages/5f/cc/dbf8e222c9039e5a2f47a72f0459c68a28db8ac90de42cffbcdaa1ca5e1c/impi_rt-2021.19.3-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-LEqktH9AcaHSCX+1q4JN9RtJ1m1l2cx+inATxC4g6z0=";
    }
    {
      name = "dpcpp_cpp_rt";
      url = "https://files.pythonhosted.org/packages/76/30/c2d7ebea3b44d9831974065e96ae4bb1e1199697d5a4913a9203807b91b7/dpcpp_cpp_rt-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-m09jOnzlW+PBkGiKJ/x+fSiJVNg06/8FlzV6A0Sd1/E=";
    }
    {
      name = "tcmlib";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    }
    {
      name = "tbb";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    }
    {
      name = "umf";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    }
    {
      name = "pyzes";
      url = "https://files.pythonhosted.org/packages/f0/4a/7f074f7c21b680d1913959029b0d2ab1768bc52df50d81388d992f2f9302/pyzes-0.1.5-py3-none-any.whl";
      hash = "sha256-zedyUg3ZDEAvuJzp2wPteMCUioZwrx5EH9EG6Pxc4C0=";
    }

    # ---- triton-xpu ----
    {
      name = "triton_xpu";
      url = "https://download-r2.pytorch.org/whl/triton_xpu-3.8.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-h5sCcwTmF5EanYcopMwOMVEvPMuv3NB9ulc73WDPsIU=";
    }

    # ---- torch + torchvision (+xpu; torch is cp313, torchvision py3-none) ----
    {
      name = "torch";
      url = "https://download-r2.pytorch.org/whl/xpu/torch-2.14.1%2Bxpu-cp313-cp313-manylinux_2_28_x86_64.whl";
      hash = "sha256-KViVg3vhs0oPUT4Y4LygC+soqF2u5z7CdzSoZt2WyjE=";
    }
    {
      name = "torchvision";
      url = "https://download-r2.pytorch.org/whl/xpu/torchvision-0.29.2%2Bxpu-py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-sVKV8DlTgPHEYDFeEWVIr7ZuHdqqXuKGLMy9zRGbjHs=";
    }
  ];

  wheelSrcs = map (w: fetchurl { inherit (w) url hash; }) wheels;

  combined = stdenv.mkDerivation {
    pname = "intel-xpu-runtime";
    version = "2026.1.0";

    srcs = wheelSrcs;

    nativeBuildInputs = [ autoPatchelfHook unzip ];
    # libstdc++ / libgcc_s come from stdenv.cc.cc.lib; zlib is a frequent
    # transitive dep of the Intel runtime libs (pti, mkl).
    buildInputs = [ stdenv.cc.cc.lib zlib ];

    # Python deps declared by the torch wheel METADATA — see header
    # comment. Without these, ``import torch._dynamo`` fails because
    # ``torch.fx.experimental.symbolic_shapes`` imports sympy.
    propagatedBuildInputs = with python.pkgs; [
      filelock
      typing-extensions
      setuptools
      sympy
      networkx
      jinja2
      fsspec
    ];

    dontUnpack = true;
    dontConfigure = true;
    dontBuild = true;
    # The wheels ship pre-stripped, pre-signed binaries — stripping would
    # only thrash the Nix hash without saving meaningful disk.
    dontStrip = true;

    # Some upstream wheels reference libs they only dlopen lazily on
    # specific hardware (e.g. NVIDIA cuda libs from torch_cpu, even
    # though we're building the xpu variant). Let auto-patchelf carry on
    # rather than failing the build for those.
    autoPatchelfIgnoreMissingDeps = true;

    installPhase = ''
      runHook preInstall

      mkdir -p "$out/${sitePackagesRel}" "$out/lib" "$out/bin" "$out/include"

      for whl in $srcs; do
        echo "unpacking $whl"
        tmp=$(mktemp -d)
        unzip -q "$whl" -d "$tmp"

        # PEP 427 wheel data scheme: ``<pkg>-<ver>.data/<scheme>/...``
        # routes to one of purelib / platlib / data / scripts / headers.
        # Everything else in the wheel goes to site-packages (purelib).
        shopt -s nullglob
        for datadir in "$tmp"/*.data; do
          [ -d "$datadir" ] || continue
          for scheme in "$datadir"/*; do
            [ -d "$scheme" ] || continue
            schemeName=$(basename "$scheme")
            case "$schemeName" in
              purelib|platlib)
                cp -af "$scheme"/. "$out/${sitePackagesRel}/"
                ;;
              data)
                cp -af "$scheme"/. "$out/"
                ;;
              scripts)
                cp -af "$scheme"/. "$out/bin/"
                ;;
              headers)
                cp -af "$scheme"/. "$out/include/"
                ;;
              *)
                echo "warning: unknown wheel scheme '$schemeName' in $whl"
                mkdir -p "$out/$schemeName"
                cp -af "$scheme"/. "$out/$schemeName/"
                ;;
            esac
          done
          rm -rf "$datadir"
        done

        # Remaining top-level entries (the actual python package +
        # ``<pkg>-<ver>.dist-info/``) go to site-packages.
        if [ -n "$(ls -A "$tmp" 2>/dev/null)" ]; then
          cp -af "$tmp"/. "$out/${sitePackagesRel}/"
        fi
        rm -rf "$tmp"
      done

      runHook postInstall
    '';
  };
in
# Single combined runtime, wrapped as a Python module so it shows up in
# ``python.withPackages``. Returned as a single-element list to keep the
# call site in package.nix unchanged (it still does ``++ xpuWheels``).
[ (python.pkgs.toPythonModule combined) ]
