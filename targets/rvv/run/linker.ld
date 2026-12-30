ENTRY(_start)
SECTIONS {
  . = 0x80000000;
  .text : { *(.text.init) *(.text*) }
  . = ALIGN(4096);
  .tohost : { *(.tohost) }
  .data : { *(.data*) *(.rodata*) }
  .bss : { *(.bss*) }
  . = ALIGN(64);
  . += 0x4000;
  _stack = .;
}
