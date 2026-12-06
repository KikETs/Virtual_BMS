#!/bin/bash
# Flash bench.elf to the NUCLEO-H563ZI, wait for g_status == DONE, then dump the result block.
# Output: out/res.bin (g_res[2][10]), out/misc.bin (g_sysclk, g_stack_used, g_cyc_ovh, g_status), out/size.txt, out/nm.txt
set -e
cd "$(dirname "$0")"
T=/opt/st/stm32cubeide_2.2.0/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.linux64_1.0.100.202602081740/tools/bin/arm-none-eabi-
CLI=~/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin/STM32_Programmer_CLI
mkdir -p out
sha256sum bench.elf > out/elf.sha256
${T}nm -S bench.elf | grep -E ' g_(res|status|cyc_ovh|stack_used|sysclk)$' > out/nm.txt
${T}size -A -d bench.elf > out/size.txt
cat *.su > out/stack_usage.txt
RES=$(awk '$4=="g_res"{print $1}' out/nm.txt); RSZ=$(awk '$4=="g_res"{print $2}' out/nm.txt)
MISC=$(awk '$4=="g_sysclk"{print $1}' out/nm.txt)
$CLI -c port=SWD mode=UR -w bench.elf -v -rst > out/flash.log
for i in $(seq 1 60); do
  sleep 2
  $CLI -c port=SWD mode=HOTPLUG -u 0x$MISC 16 out/misc.bin > /dev/null
  st=$(od -An -tx4 -j12 -N4 out/misc.bin | tr -d ' ')
  echo "poll $i status $st"
  [ "$st" = "d0e0d0e0" ] && break
done
[ "$st" = "d0e0d0e0" ] || { echo "not done"; exit 1; }
$CLI -c port=SWD mode=HOTPLUG -u 0x$RES 0x$RSZ out/res.bin > /dev/null
od -An -tu4 out/misc.bin
