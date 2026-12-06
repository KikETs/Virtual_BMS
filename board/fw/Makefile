TOOL ?= /opt/st/stm32cubeide_2.2.0/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.linux64_1.0.100.202602081740/tools/bin/arm-none-eabi-
FW   ?= $(HOME)/STM32Cube/Repository/STM32Cube_FW_H5_V1.7.0
EX    = $(FW)/Projects/NUCLEO-H563ZI/Examples/GPIO/GPIO_IOToggle
HAL   = $(FW)/Drivers/STM32H5xx_HAL_Driver
CC    = $(TOOL)gcc
SIZE  = $(TOOL)size
NM    = $(TOOL)nm

ARCH  = -mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard
# -std=c11 keeps floating-point contraction off, as in the host float32 check
CFLAGS = $(ARCH) -O2 -std=c11 -fno-math-errno -ffunction-sections -fdata-sections -fstack-usage -Wall \
         -Wno-missing-braces -Wno-unused-parameter -DSTM32H563xx -DUSE_HAL_DRIVER \
         -I. -I.. -I$(EX)/Inc -I$(HAL)/Inc -I$(FW)/Drivers/CMSIS/Device/ST/STM32H5xx/Include -I$(FW)/Drivers/CMSIS/Include
LDFLAGS = $(ARCH) -T$(EX)/STM32CubeIDE/STM32H563ZITX_FLASH.ld --specs=nano.specs --specs=nosys.specs \
          -Wl,--gc-sections -Wl,--defsym=_sstack=_end -Wl,-Map=bench.map

APP  = main.c ../run_all.c ../configs.c ../bms_est.c
SYS  = $(EX)/Src/system_stm32h5xx.c
HALS = $(addprefix $(HAL)/Src/stm32h5xx_hal, .c _cortex.c _rcc.c _rcc_ex.c _pwr.c _pwr_ex.c _flash.c _flash_ex.c _icache.c _gpio.c)
ASM  = $(FW)/Drivers/CMSIS/Device/ST/STM32H5xx/Source/Templates/gcc/startup_stm32h563xx.s

bench.elf: $(APP) $(SYS) $(HALS) $(ASM) ../vec.h
	$(CC) $(CFLAGS) $(APP) $(SYS) $(HALS) $(ASM) $(LDFLAGS) -lm -o $@
	$(SIZE) -A -d $@ | grep -E '^\.(text|rodata|data|bss)|^Total'
	$(SIZE) $@
	$(NM) -S $@ | grep -E ' g_(res|status|cyc_ovh|stack_used|sysclk)$$'

clean:
	rm -f bench.elf bench.map *.su ../*.su
