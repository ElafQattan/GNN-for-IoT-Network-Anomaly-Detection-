/* 16x2 character LCD (HD44780) on the EduBase-V2 board, 4-bit mode, write-only.
 * Default: serial interface (jumper J23 on the 2 right-hand pins, factory setting):
 *   74HCT595 fed by SSI2 (PB4 clock, PB7 data), latched by PC6.
 * -DLCD_PARALLEL=1: parallel interface (J23 on the 2 left-hand pins): RS = PE0, EN = PC6, D4..D7 = PA2..PA5.
 * Source: EduBase-V2 Trainer User's Guide v1.13, section 4.8. */
#ifndef EDUBASE_LCD_H
#define EDUBASE_LCD_H
#include <stdint.h>

void lcd_init(void);                       /* needs the DWT cycle counter running at 80 MHz */
void lcd_clear(void);
void lcd_line(int row, const char *text);  /* writes row 0 or 1, padded with spaces to 16 chars */
void delay_ms(uint32_t ms);

#endif
