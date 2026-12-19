/* Tiva C LaunchPad (TM4C123GH6PM, ARM Cortex-M4F) - GNN intrusion detection on the board.
 *
 * Runs the compressed GraphSAGE on the real test windows stored in flash (test_windows.h),
 * measures the time of every window with the DWT cycle counter, checks the result against
 * PyTorch and prints a report on UART0 (the LaunchPad's USB virtual COM port, 115200 8N1).
 * The green LED (PF3) turns on if every device gets the same decision as PyTorch, red (PF1) if not.
 *
 * On the EduBase-V2 board the results also cycle on the 16x2 LCD (edubase_lcd.c); every screen
 * runs the model again on the board, so the time shown is measured live.
 *
 * Bare-metal register code, no TivaWare needed. In Keil: device TM4C123GH6PM, add this file,
 * gnn_infer.c, and the device's startup file (startup_TM4C123.s + system_TM4C123.c from the pack),
 * Floating Point Hardware = "Use Single Precision". See 7_edge_deployment/arm_cortex/README.md.
 */
#include <stdint.h>
#include "gnn_infer.h"
#include "test_windows.h"
#include "edubase_lcd.h"

#define REG(a) (*((volatile uint32_t *)(a)))
/* system control */
#define SYSCTL_RIS        REG(0x400FE050)
#define SYSCTL_RCC        REG(0x400FE060)
#define SYSCTL_RCC2       REG(0x400FE070)
#define SYSCTL_RCGCGPIO   REG(0x400FE608)
#define SYSCTL_RCGCUART   REG(0x400FE618)
#define SYSCTL_PRGPIO     REG(0x400FEA08)
#define SYSCTL_PRUART     REG(0x400FEA18)
/* GPIO port A (UART0 pins) and port F (LEDs) */
#define GPIOA_AFSEL REG(0x40004420)
#define GPIOA_DEN   REG(0x4000451C)
#define GPIOA_AMSEL REG(0x40004528)
#define GPIOA_PCTL  REG(0x4000452C)
#define GPIOF_DATA  REG(0x400253FC)
#define GPIOF_DIR   REG(0x40025400)
#define GPIOF_DEN   REG(0x4002551C)
/* UART0 */
#define UART0_DR   REG(0x4000C000)
#define UART0_FR   REG(0x4000C018)
#define UART0_IBRD REG(0x4000C024)
#define UART0_FBRD REG(0x4000C028)
#define UART0_LCRH REG(0x4000C02C)
#define UART0_CTL  REG(0x4000C030)
#define UART0_CC   REG(0x4000CFC8)
/* core: FPU access and the DWT cycle counter */
#define SCB_CPACR  REG(0xE000ED88)
#define DEMCR      REG(0xE000EDFC)
#define DWT_CTRL   REG(0xE0001000)
#define DWT_CYCCNT REG(0xE0001004)

#define CPU_HZ 80000000u

static void clock_80mhz(void)              /* 16 MHz crystal -> PLL 400 MHz / 5 = 80 MHz */
{
    SYSCTL_RCC2 |= 0x80000000u;            /* USERCC2 */
    SYSCTL_RCC2 |= 0x00000800u;            /* BYPASS2 while the PLL starts */
    SYSCTL_RCC = (SYSCTL_RCC & ~0x000007C0u) | 0x00000540u;   /* XTAL = 16 MHz */
    SYSCTL_RCC2 &= ~0x00000070u;           /* OSCSRC2 = main oscillator */
    SYSCTL_RCC2 &= ~0x00002000u;           /* PLL on */
    SYSCTL_RCC2 |= 0x40000000u;            /* DIV400 */
    SYSCTL_RCC2 = (SYSCTL_RCC2 & ~0x1FC00000u) | (4u << 22);  /* divide by 5 */
    while ((SYSCTL_RIS & 0x00000040u) == 0) { }               /* wait for PLL lock */
    SYSCTL_RCC2 &= ~0x00000800u;           /* use the PLL */
}

static void uart0_init(void)               /* 115200 baud, 8N1, on PA0/PA1 */
{
    SYSCTL_RCGCUART |= 1u;
    SYSCTL_RCGCGPIO |= 1u;
    while ((SYSCTL_PRUART & 1u) == 0 || (SYSCTL_PRGPIO & 1u) == 0) { }
    UART0_CTL = 0;
    UART0_IBRD = 43;                       /* 80e6 / (16 * 115200) = 43.40 */
    UART0_FBRD = 26;                       /* 0.40 * 64 = 26 */
    UART0_LCRH = 0x70;                     /* 8 bits, FIFO on */
    UART0_CC = 0;                          /* system clock */
    UART0_CTL = 0x301;                     /* UART, TX, RX on */
    GPIOA_AFSEL |= 0x03;
    GPIOA_PCTL = (GPIOA_PCTL & ~0xFFu) | 0x11u;
    GPIOA_DEN |= 0x03;
    GPIOA_AMSEL &= ~0x03u;
}

static void leds_init(void)
{
    SYSCTL_RCGCGPIO |= 0x20u;
    while ((SYSCTL_PRGPIO & 0x20u) == 0) { }
    GPIOF_DIR |= 0x0E;
    GPIOF_DEN |= 0x0E;
}

static void putc_(char c) { while (UART0_FR & 0x20u) { } UART0_DR = (uint32_t)c; }
static void puts_(const char *s) { while (*s) { if (*s == '\n') putc_('\r'); putc_(*s++); } }
static void putu(uint32_t v)
{
    char b[11]; int i = 0;
    do { b[i++] = (char)('0' + v % 10u); v /= 10u; } while (v);
    while (i) putc_(b[--i]);
}
static void putfix(float v, int decimals)       /* small printf replacement for floats */
{
    uint32_t scale = 1, ip, fp; int i;
    if (v < 0) { putc_('-'); v = -v; }
    for (i = 0; i < decimals; i++) scale *= 10u;
    ip = (uint32_t)v;
    fp = (uint32_t)((v - (float)ip) * (float)scale + 0.5f);
    if (fp >= scale) { ip++; fp -= scale; }
    putu(ip); putc_('.');
    for (i = decimals - 1; i >= 0; i--) { uint32_t d = scale / 10u; putc_((char)('0' + fp / d)); fp %= d; scale = d; }
}

/* tiny string builder for the LCD */
static char *s_cat(char *d, const char *s) { while (*s) *d++ = *s++; *d = 0; return d; }
static char *s_u(char *d, uint32_t v)
{
    char b[11]; int i = 0;
    do { b[i++] = (char)('0' + v % 10u); v /= 10u; } while (v);
    while (i) *d++ = b[--i];
    *d = 0; return d;
}

static void lcd_demo(int all_same, int total_same, int total_devices)   /* never returns */
{
    static float p[MAX_TEST_DEVICES];
    char l1[24], l2[24], *e;
    int w, i;
    lcd_init();
    for (;;) {
        lcd_line(0, "GNN IDS on ARM");
        lcd_line(1, "GraphSAGE 12 KB");
        delay_ms(3000);
        for (w = 0; w < N_TEST_WINDOWS; w++) {
            const test_window_t *t = &TEST_WINDOWS[w];
            uint32_t c0, cycles, ms; int tp = 0, fp = 0, fn = 0;
            lcd_line(0, "Analysing...");
            lcd_line(1, "");
            c0 = DWT_CYCCNT;
            gnn_forward(t->x, FEATURE_SCALE, t->n, t->src, t->dst, t->m, p);   /* live run */
            cycles = DWT_CYCCNT - c0;
            for (i = 0; i < t->n; i++) {
                int flag = p[i] >= 0.5f;
                tp += flag && t->y[i]; fp += flag && !t->y[i]; fn += !flag && t->y[i];
            }
            ms = (cycles + CPU_HZ / 2000u) / (CPU_HZ / 1000u);               /* rounded ms */
            e = s_cat(l1, "W"); e = s_u(e, (uint32_t)t->id); e = s_cat(e, " ");
            e = s_u(e, (uint32_t)t->n); e = s_cat(e, "dev ");
            e = s_u(e, ms); s_cat(e, "ms");
            e = s_cat(l2, "Found "); e = s_u(e, (uint32_t)tp); e = s_cat(e, "/"); e = s_u(e, (uint32_t)(tp + fn));
            e = s_cat(e, " FA "); s_u(e, (uint32_t)fp);
            lcd_line(0, l1);
            lcd_line(1, l2);
            delay_ms(3500);
        }
        lcd_line(0, all_same ? "RESULT: PASS" : "RESULT: FAIL");
        e = s_u(l2, (uint32_t)total_same); e = s_cat(e, "/"); e = s_u(e, (uint32_t)total_devices); s_cat(e, " =PyTorch");
        lcd_line(1, l2);
        delay_ms(4000);
    }
}

int main(void)
{
    static float p[MAX_TEST_DEVICES];
    int w, i, all_same = 1, total_same = 0, total_devices = 0;
    SCB_CPACR |= (0xFu << 20);                 /* FPU on (also done by SystemInit) */
    clock_80mhz();
    uart0_init();
    leds_init();
    DEMCR |= (1u << 24);                       /* enable the DWT cycle counter */
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;

    puts_("\nGNN intrusion detection on ARM Cortex-M4F (TM4C123G, 80 MHz)\n");
    puts_("GraphSAGE 92 -> 64 -> 2, 8-bit weights\n\n");
    for (w = 0; w < N_TEST_WINDOWS; w++) {
        const test_window_t *t = &TEST_WINDOWS[w];
        uint32_t c0, cycles; float max_diff = 0.0f;
        int tp = 0, fp = 0, fn = 0, same = 0;
        c0 = DWT_CYCCNT;
        if (gnn_forward(t->x, FEATURE_SCALE, t->n, t->src, t->dst, t->m, p) != 0) { puts_("window too large\n"); continue; }
        cycles = DWT_CYCCNT - c0;
        for (i = 0; i < t->n; i++) {
            float d = p[i] - t->expected[i];
            int flag = p[i] >= 0.5f;
            if (d < 0) d = -d;
            if (d > max_diff) max_diff = d;
            same += flag == (t->expected[i] >= 0.5f);
            tp += flag && t->y[i]; fp += flag && !t->y[i]; fn += !flag && t->y[i];
        }
        if (same != t->n) all_same = 0;
        total_same += same; total_devices += t->n;
        puts_("window "); putu(t->id); puts_(": "); putu(t->n); puts_(" devices, "); putu(t->m); puts_(" links | ");
        putu(cycles); puts_(" cycles = "); putfix((float)cycles * 1000.0f / (float)CPU_HZ, 3); puts_(" ms | found ");
        putu((uint32_t)tp); puts_(" of "); putu((uint32_t)(tp + fn)); puts_(" attackers, "); putu((uint32_t)fp);
        puts_(" false alarms | same as PyTorch: "); putu((uint32_t)same); puts_("/"); putu(t->n);
        puts_(", max diff "); putfix(max_diff * 1e6f, 2); puts_("e-6\n");
        for (i = 0; i < t->n; i++)              /* machine-readable lines for check_board_output.py */
            if (p[i] >= 0.5f || t->y[i]) {
                puts_("  P "); putu(t->id); puts_(" "); putu((uint32_t)i); puts_(" "); putfix(p[i], 6); puts_("\n");
            }
    }
    puts_(all_same ? "\nRESULT: PASS (same decisions as PyTorch)\n" : "\nRESULT: FAIL\n");
    GPIOF_DATA = all_same ? 0x08u : 0x02u;      /* green or red LED */
    lcd_demo(all_same, total_same, total_devices);   /* EduBase-V2 LCD; harmless without it */
    return 0;
}
