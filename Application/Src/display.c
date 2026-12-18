/**
 * @file    display.c
 * @brief   The 800x480 display, in three zones:
 *            left band  (0-159)   : test status - last label typed, frame number, fps, threshold
 *            centre     (160-639) : camera preview with the framing guide. Display and network use the same square
 *                                   crop of the sensor, so one network-input pixel = 15x15 screen pixels:
 *                                   green box = size of an MNIST digit (20 of 32 pixels), red box = firmware frame
 *            right band (640-799) : decision (digit in green, or "?" when abstaining) and the 32x32 network input
 *          Two layers: the camera preview (layer 1, RGB565) and the drawings above it (layer 2, ARGB4444).
 *          LCD_Layers_Init is the initialisation of the ST example.
 */
#include <assert.h>
#include "display.h"
#include "app_camerapipeline.h"   /* SCREEN_WIDTH, SCREEN_HEIGHT */
#include "app_config.h"
#include "app_settings.h"
#include "stm32n6570_discovery_lcd.h"
#include "stm32_lcd.h"
#include "stm32_lcd_ex.h"

#define LCD_FG_WIDTH   SCREEN_WIDTH
#define LCD_FG_HEIGHT  SCREEN_HEIGHT
#define LCD_FG_FRAMEBUFFER_SIZE  (LCD_FG_WIDTH * LCD_FG_HEIGHT * 2)

#define CAM_X0      ((LCD_FG_WIDTH - LCD_FG_HEIGHT) / 2)        /* 160 */
#define NN_PX       (LCD_FG_HEIGHT / STAI_NETWORK_IN_1_HEIGHT)  /* 15 screen pixels per network-input pixel */
#define GUIDE_SIZE  (20 * NN_PX)                                /* 300 */
#define RIGHT_X0    (CAM_X0 + LCD_FG_HEIGHT)                    /* 640 */
#define INPUT_ZOOM  4                                           /* 32x32 input shown as 128x128 */
#define ARGB4444_GREEN 0xF0F0
#define ARGB4444_GREY  0xF999
#define ARGB4444_WHITE 0xFFFF

typedef struct { uint32_t X0, Y0, XSize, YSize; } Rectangle_TypeDef;

static Rectangle_TypeDef lcd_bg_area = {   /* camera preview; its size is set by the camera pipeline */
#if ASPECT_RATIO_MODE == ASPECT_RATIO_CROP || ASPECT_RATIO_MODE == ASPECT_RATIO_FIT
  .X0 = (LCD_FG_WIDTH - LCD_FG_HEIGHT) / 2,
#else
  .X0 = 0,
#endif
  .Y0 = 0, .XSize = 0, .YSize = 0,
};
static Rectangle_TypeDef lcd_fg_area = { .X0 = 0, .Y0 = 0, .XSize = LCD_FG_WIDTH, .YSize = LCD_FG_HEIGHT };

/* Frame buffers in the external PSRAM: the preview, and two buffers for the drawings (one shown, one drawn) */
__attribute__ ((section (".psram_bss"))) __attribute__ ((aligned (32)))
static uint8_t lcd_bg_buffer[800 * 480 * 2];
__attribute__ ((section (".psram_bss"))) __attribute__ ((aligned (32)))
static uint8_t lcd_fg_buffer[2][LCD_FG_WIDTH * LCD_FG_HEIGHT * 2];
static int lcd_fg_buffer_rd_idx;

static void LCD_Layers_Init(void)
{
  BSP_LCD_LayerConfig_t layer = {0};
  BSP_LCD_Init(0, LCD_ORIENTATION_LANDSCAPE);

  /* Layer 1: camera preview */
  layer.X0          = lcd_bg_area.X0;
  layer.Y0          = lcd_bg_area.Y0;
  layer.X1          = lcd_bg_area.X0 + lcd_bg_area.XSize;
  layer.Y1          = lcd_bg_area.Y0 + lcd_bg_area.YSize;
  layer.PixelFormat = LCD_PIXEL_FORMAT_RGB565;
  layer.Address     = (uint32_t) lcd_bg_buffer;
  BSP_LCD_ConfigLayer(0, LTDC_LAYER_1, &layer);

  /* Layer 2: drawings */
  layer.X0          = lcd_fg_area.X0;
  layer.Y0          = lcd_fg_area.Y0;
  layer.X1          = lcd_fg_area.X0 + lcd_fg_area.XSize;
  layer.Y1          = lcd_fg_area.Y0 + lcd_fg_area.YSize;
  layer.PixelFormat = LCD_PIXEL_FORMAT_ARGB4444;
  layer.Address     = (uint32_t) lcd_fg_buffer;
  BSP_LCD_ConfigLayer(0, LTDC_LAYER_2, &layer);

  UTIL_LCD_SetFuncDriver(&LCD_Driver);
  UTIL_LCD_SetLayer(LTDC_LAYER_2);
  UTIL_LCD_Clear(0x00000000);
  UTIL_LCD_SetFont(&Font20);
  UTIL_LCD_SetBackColor(0x40000000);
  UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_WHITE);
}

void Display_Init(uint32_t camera_width, uint32_t camera_height)
{
  lcd_bg_area.XSize = camera_width;
  lcd_bg_area.YSize = camera_height;
  LCD_Layers_Init();
}

uint8_t *Display_CameraBuffer(void)
{
  return lcd_bg_buffer;
}

/* Fill a rectangle of the drawing buffer (ARGB4444) */
static void Fg_FillBlock(int x, int y, int w, int h, uint16_t color)
{
  uint16_t *fb = (uint16_t *)lcd_fg_buffer[lcd_fg_buffer_rd_idx];
  for (int j = y; j < y + h; j++)
    for (int i = x; i < x + w; i++)
      fb[j * LCD_FG_WIDTH + i] = color;
}

/* Draw a Font24 character enlarged 'scale' times (Font24 is the largest font available) */
static void Fg_DrawBigChar(int x, int y, char c, int scale, uint16_t color)
{
  const sFONT *f = &Font24;
  const int bytes_per_row = (f->Width + 7) / 8;
  const uint8_t *glyph = &f->table[(c - ' ') * f->Height * bytes_per_row];
  for (int r = 0; r < f->Height; r++)
    for (int col = 0; col < f->Width; col++)
      if (glyph[r * bytes_per_row + col / 8] & (0x80 >> (col % 8)))
        Fg_FillBlock(x + col * scale, y + r * scale, scale, scale, color);
}

void Display_Update(uint32_t frame_id, float fps, char label, Decision_t d, const uint8_t *net_img)
{
  int ret = HAL_LTDC_SetAddress_NoReload(&hlcd_ltdc, (uint32_t) lcd_fg_buffer[lcd_fg_buffer_rd_idx], LTDC_LAYER_2);
  assert(ret == HAL_OK);
  UTIL_LCD_Clear(0);
  UTIL_LCD_SetFont(&Font20);

  /* Centre: framing guide and firmware frame */
  const int gx = CAM_X0 + (LCD_FG_HEIGHT - GUIDE_SIZE) / 2, gy = (LCD_FG_HEIGHT - GUIDE_SIZE) / 2;
  UTIL_LCD_DrawRect(gx, gy, GUIDE_SIZE, GUIDE_SIZE, UTIL_LCD_COLOR_GREEN);
  UTIL_LCD_DrawRect(gx + 1, gy + 1, GUIDE_SIZE - 2, GUIDE_SIZE - 2, UTIL_LCD_COLOR_GREEN);
  const int fr = PREPROC_BORDER * NN_PX;
  UTIL_LCD_DrawRect(CAM_X0 + fr, fr, LCD_FG_HEIGHT - 2 * fr, LCD_FG_HEIGHT - 2 * fr, UTIL_LCD_COLOR_RED);

  /* Left band: test status */
  UTIL_LCDEx_PrintfAt(10, 20, LEFT_MODE, "LABEL");
  Fg_DrawBigChar(40, 50, label, 3, ARGB4444_WHITE);
  UTIL_LCDEx_PrintfAt(10, 160, LEFT_MODE, "FRAME");
  UTIL_LCDEx_PrintfAt(10, 185, LEFT_MODE, "%lu", (unsigned long)frame_id);
  UTIL_LCDEx_PrintfAt(10, 230, LEFT_MODE, "%.1f fps", fps);
  UTIL_LCDEx_PrintfAt(10, 275, LEFT_MODE, "thr %.2f", ACCEPT_THRESHOLD);

  /* Right band: decision */
  const int pct = (int)(d.prob * 100.0f + 0.5f);
  if (d.answered)
  {
    Fg_DrawBigChar(RIGHT_X0 + 37, 20, (char)('0' + d.digit), 5, ARGB4444_GREEN);
    UTIL_LCDEx_PrintfAt(RIGHT_X0 + 45, 150, LEFT_MODE, "%d%%", pct);
  }
  else
  {
    Fg_DrawBigChar(RIGHT_X0 + 37, 20, '?', 5, ARGB4444_GREY);
    UTIL_LCDEx_PrintfAt(RIGHT_X0 + 10, 150, LEFT_MODE, "ABSTAIN");
    UTIL_LCDEx_PrintfAt(RIGHT_X0 + 10, 175, LEFT_MODE, "max %d%%", pct);
  }

  /* Right band: the 32x32 network input, enlarged */
  UTIL_LCDEx_PrintfAt(RIGHT_X0 + 10, 260, LEFT_MODE, "NET INPUT");
  const int ix = RIGHT_X0 + (160 - 32 * INPUT_ZOOM) / 2, iy = 290;
  for (int y = 0; y < 32; y++)
    for (int x = 0; x < 32; x++)
    {
      uint16_t n = net_img[y * 32 + x] >> 4;
      Fg_FillBlock(ix + x * INPUT_ZOOM, iy + y * INPUT_ZOOM, INPUT_ZOOM, INPUT_ZOOM,
                   (uint16_t)(0xF000 | (n << 8) | (n << 4) | n));
    }
  UTIL_LCD_DrawRect(ix - 1, iy - 1, 32 * INPUT_ZOOM + 2, 32 * INPUT_ZOOM + 2, UTIL_LCD_COLOR_WHITE);

  SCB_CleanDCache_by_Addr(lcd_fg_buffer[lcd_fg_buffer_rd_idx], LCD_FG_FRAMEBUFFER_SIZE);
  ret = HAL_LTDC_ReloadLayer(&hlcd_ltdc, LTDC_RELOAD_VERTICAL_BLANKING, LTDC_LAYER_2);
  assert(ret == HAL_OK);
  (void)ret;
  lcd_fg_buffer_rd_idx = 1 - lcd_fg_buffer_rd_idx;
}
