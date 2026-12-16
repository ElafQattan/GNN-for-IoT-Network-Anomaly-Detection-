/* 16x2 LCD driver for the EduBase-V2 board. Bare-metal registers.
 *
 * Pin use from the EduBase-V2 Trainer User's Guide (v1.13), section 4.8:
 *  - serial interface (jumper J23 on the 2 right-hand pins, the factory setting): a 74HCT595 shift
 *    register drives the LCD. Its data comes from SPI (SSI2: PB4 = clock, PB7 = data) and PC6 latches
 *    it. Bits of the 595: QA = RS, QB = EN, QE..QH = DB4..DB7.
 *  - parallel interface (J23 on the 2 left-hand pins): PA2..PA5 = DB4..DB7, PE0 = RS, PC6 = EN.
 * The LCD is wired write-only in both cases. Build with -DLCD_PARALLEL=1 for the parallel jumper.
 */
#include "edubase_lcd.h"

#ifndef LCD_PARALLEL
#define LCD_PARALLEL 0
#endif

#define REG(a) (*((volatile uint32_t *)(a)))
#define SYSCTL_RCGCGPIO REG(0x400FE608)
#define SYSCTL_RCGCSSI  REG(0x400FE61C)
#define SYSCTL_PRGPIO   REG(0x400FEA08)
#define SYSCTL_PRSSI    REG(0x400FEA1C)
#define DWT_CYCCNT      REG(0xE0001004)

#define GPIOA 0x40004000u
#define GPIOB 0x40005000u
#define GPIOC 0x40006000u
#define GPIOE 0x40024000u
#define DIR(p)   REG((p) + 0x400u)
#define AFSEL(p) REG((p) + 0x420u)
#define DEN(p)   REG((p) + 0x51Cu)
#define AMSEL(p) REG((p) + 0x528u)
#define PCTL(p)  REG((p) + 0x52Cu)
#define DATA(p, mask) REG((p) + ((uint32_t)(mask) << 2))   /* masked access: only these bits change */

#define SSI2_CR0  REG(0x4000A000)
#define SSI2_CR1  REG(0x4000A004)
#define SSI2_DR   REG(0x4000A008)
#define SSI2_SR   REG(0x4000A00C)
#define SSI2_CPSR REG(0x4000A010)
#define SSI2_CC   REG(0x4000AFC8)

#define PC6 0x40u       /* EN (parallel) or 595 latch (serial). PC0..PC3 are JTAG: never touch them */

static void delay_us(uint32_t us)
{
    uint32_t t0 = DWT_CYCCNT, n = us * 80u;
    while ((DWT_CYCCNT - t0) < n) { }
}

void delay_ms(uint32_t ms) { while (ms--) delay_us(1000u); }

#if LCD_PARALLEL
static void port_init(void)
{
    SYSCTL_RCGCGPIO |= 0x15u;              /* ports A, C, E */
    while ((SYSCTL_PRGPIO & 0x15u) != 0x15u) { }
    AFSEL(GPIOA) &= ~0x3Cu; AMSEL(GPIOA) &= ~0x3Cu; DIR(GPIOA) |= 0x3Cu; DEN(GPIOA) |= 0x3Cu;
    AFSEL(GPIOC) &= ~PC6;   AMSEL(GPIOC) &= ~PC6;   DIR(GPIOC) |= PC6;   DEN(GPIOC) |= PC6;
    AFSEL(GPIOE) &= ~0x01u; AMSEL(GPIOE) &= ~0x01u; DIR(GPIOE) |= 0x01u; DEN(GPIOE) |= 0x01u;
    DATA(GPIOC, PC6) = 0u;
}

static void nibble(uint8_t v, int rs)
{
    DATA(GPIOE, 0x01u) = rs ? 0x01u : 0u;
    DATA(GPIOA, 0x3Cu) = (uint32_t)(v & 0x0Fu) << 2;
    delay_us(1);
    DATA(GPIOC, PC6) = PC6;
    delay_us(1);
    DATA(GPIOC, PC6) = 0u;
    delay_us(1);
}
#else
static void port_init(void)
{
    SYSCTL_RCGCSSI |= 0x04u;               /* SSI2 */
    SYSCTL_RCGCGPIO |= 0x06u;              /* ports B, C */
    while ((SYSCTL_PRGPIO & 0x06u) != 0x06u || (SYSCTL_PRSSI & 0x04u) == 0) { }
    AFSEL(GPIOB) |= 0x90u;                 /* PB4 = SSI2Clk, PB7 = SSI2Tx */
    PCTL(GPIOB) = (PCTL(GPIOB) & 0x0FF0FFFFu) | 0x20020000u;
    AMSEL(GPIOB) &= ~0x90u;
    DEN(GPIOB) |= 0x90u;
    AFSEL(GPIOC) &= ~PC6; AMSEL(GPIOC) &= ~PC6; DIR(GPIOC) |= PC6; DEN(GPIOC) |= PC6;
    DATA(GPIOC, PC6) = 0u;
    SSI2_CR1 = 0;                          /* off, master */
    SSI2_CC = 0;                           /* system clock */
    SSI2_CPSR = 16;                        /* 80 MHz / 16 = 5 MHz */
    SSI2_CR0 = 0x0007u;                    /* 8 bits, SPI mode 0 */
    SSI2_CR1 = 0x02u;                      /* on */
}

static void shift_out(uint8_t b)           /* send one byte to the 74HCT595 and latch it */
{
    while ((SSI2_SR & 0x02u) == 0) { }     /* room in the FIFO */
    SSI2_DR = b;
    while (SSI2_SR & 0x10u) { }            /* wait until sent */
    DATA(GPIOC, PC6) = PC6;                /* rising edge copies the byte to QA..QH */
    DATA(GPIOC, PC6) = 0u;
}

static void nibble(uint8_t v, int rs)
{
    uint8_t b = (uint8_t)(((v & 0x0Fu) << 4) | (rs ? 0x01u : 0u));
    shift_out(b);                          /* data and RS first */
    delay_us(1);
    shift_out((uint8_t)(b | 0x02u));       /* EN high */
    delay_us(1);
    shift_out(b);                          /* EN low: the LCD reads the nibble */
    delay_us(1);
}
#endif

static void write8(uint8_t v, int rs)
{
    nibble((uint8_t)(v >> 4), rs);
    nibble(v, rs);
    delay_us(50);                          /* most commands take 37 us */
}

static void command(uint8_t c) { write8(c, 0); if (c < 4) delay_ms(2); }   /* clear/home take 1.5 ms */

void lcd_init(void)
{
    port_init();
    delay_ms(40);                          /* HD44780 power-on reset into 4-bit mode */
    nibble(0x3, 0); delay_ms(5);
    nibble(0x3, 0); delay_us(150);
    nibble(0x3, 0); delay_us(150);
    nibble(0x2, 0); delay_us(150);
    command(0x28);                         /* 4-bit, 2 lines, 5x8 font */
    command(0x08);                         /* display off */
    command(0x01);                         /* clear */
    command(0x06);                         /* cursor moves right */
    command(0x0C);                         /* display on, no cursor */
}

void lcd_clear(void) { command(0x01); }

void lcd_line(int row, const char *text)
{
    int i;
    command((uint8_t)(row ? 0xC0 : 0x80));
    for (i = 0; i < 16; i++)
        write8((uint8_t)(*text ? *text++ : ' '), 1);
}
