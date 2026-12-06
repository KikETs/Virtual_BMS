cd ~/VirtualBMS_board/fw
CLI=~/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin/STM32_Programmer_CLI
mkdir -p out_nopoll
RES=$(awk '$4=="g_res"{print $1}' out/nm.txt); RSZ=$(awk '$4=="g_res"{print $2}' out/nm.txt); MISC=$(awk '$4=="g_sysclk"{print $1}' out/nm.txt)
$CLI -c port=SWD mode=UR -rst > out_nopoll/reset.log
sleep 45
$CLI -c port=SWD mode=HOTPLUG -u 0x$MISC 16 out_nopoll/misc.bin > /dev/null
$CLI -c port=SWD mode=HOTPLUG -u 0x$RES 0x$RSZ out_nopoll/res.bin > /dev/null
od -An -tx4 out_nopoll/misc.bin