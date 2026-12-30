#!/usr/bin/env bash
# Add upstream TestDefaultPynqConfig to a prepared TVM build. Verilator 5.022, JDK 20.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
root=$(realpath "${1:?pass the FSIM build directory}")
test -x "$root/venv/bin/python"
export VERILATOR_INC_DIR=${VERILATOR_INC_DIR:-$(verilator -getenv VERILATOR_ROOT)/include}
test -f "$VERILATOR_INC_DIR/verilated_threads.cpp"
mkdir "$root/tsim"
cd "$root/tsim"
export TMPDIR=$PWD CCACHE_DISABLE=1
python3 "$here/../../../tools/source.py" export tvm-vta hw
sed -i 's/"TARGET" : "sim"/"TARGET" : "tsim"/' hw/config/vta_config.json
# Adapt the host API and orderly shutdown. All Chisel, SV and hardware DPI sources stay upstream.
patch -d hw -p1 --fuzz=0 < "$here/tsim-driver.patch"

# Use the stock build definition without the old scalastyle plugin.
mkdir -p chisel/project rtl home
cp -R hw/hardware/chisel/{src,build.sbt} chisel/
echo 'sbt.version=1.10.7' >chisel/project/build.properties
printf '[repositories]\n  maven-central: https://repo.maven.apache.org/maven2/\n' >repositories
curl -fsSL --retry 2 https://repo.maven.apache.org/maven2/org/scala-sbt/sbt-launch/1.10.7/sbt-launch-1.10.7.jar -o sbt.jar
echo '3cca02818047327a83efde776103a1ef92f76f72c062badbbb062499a3270c07  sbt.jar' | sha256sum -c
(
    cd chisel
    export COURSIER_CACHE="$TMPDIR/coursier" HOME="$TMPDIR/home"
    java -XX:ActiveProcessorCount="${JOBS:-4}" -Xmx5G -Duser.home="$HOME" -Djava.io.tmpdir=. \
        -Dsbt.server.autostart=false -Dsbt.server.forcestart=true -Dsbt.override.build.repos=true \
        -Dsbt.repository.config="$TMPDIR/repositories" -jar ../sbt.jar \
        "runMain vta.TestDefaultPynqConfig --target-dir $TMPDIR/rtl -o Test.DefaultPynqConfig"
)
verilator --version
verilator --cc +define+RANDOMIZE_GARBAGE_ASSIGN +define+RANDOMIZE_REG_INIT +define+RANDOMIZE_MEM_INIT \
    --x-assign unique --output-split 20000 --output-split-cfuncs 20000 --top-module Test \
    --Mdir "$PWD/obj" -I"$PWD/rtl" rtl/Test.DefaultPynqConfig.sv
make -C obj -j"${JOBS:-4}" -f VTest.mk CXXFLAGS="-fPIC -DVL_USER_FINISH" \
    VTest__ALL.a verilated.o verilated_dpi.o verilated_threads.o
# TVM's driver and the RTL library each link Verilator. Keep their contexts separate.
mkdir lib
echo '{ global: VTADPIInit; VTADPISim; local: *; };' > exports.map
g++ -fPIC -O2 -std=c++17 -DVL_TSIM_NAME=VTest -DVL_USER_FINISH -DVM_TRACE=0 \
    -Iobj -I"$VERILATOR_INC_DIR" -I"$VERILATOR_INC_DIR/vltstd" -Ihw/include \
    -I"$root/tvm/include" -I"$root/tvm/3rdparty/dlpack/include" -include VTest.h -include VTest__Dpi.h \
    -shared -Wl,--version-script=exports.map hw/hardware/dpi/tsim_device.cc \
    obj/VTest__ALL.a obj/verilated{,_dpi,_threads}.o -o lib/libvta_hw.so
"$here/build_runtime.sh" "$root" tsim
sha256sum rtl/Test.DefaultPynqConfig.sv lib/libvta_{tsim,hw}.so
