/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * <h2><center>&copy; Copyright (c) 2019 STMicroelectronics.
  * All rights reserved.</center></h2>
  *
  * This software component is licensed by ST under BSD 3-Clause license,
  * the "License"; You may not use this file except in compliance with the
  * License. You may obtain a copy of the License at:
  *                        opensource.org/licenses/BSD-3-Clause
  *
  ******************************************************************************
  */

#include "main.h"
#include "stdio.h"
#include <integer.h>
#include "fatfs_platform.h"
#include "string.h"
#include "stdlib.h"
#include "FSIO.h"

SPI_HandleTypeDef hspi5;
UART_HandleTypeDef huart3;
PCD_HandleTypeDef hpcd_USB_OTG_FS;

/* ---- Ajouts manuels : GPS + AHT30 (pas de regeneration CubeMX) ---- */
I2C_HandleTypeDef hi2c4;
UART_HandleTypeDef huart6;

/* ---- Ajout manuel : capteur temperature interne STM32 (ADC3) ---- */
ADC_HandleTypeDef hadc3;

#define AHT30_ADDR              (0x38 << 1)
#define AHT30_CMD_INIT          0xBE
#define AHT30_CMD_TRIGGER       0xAC
#define AHT30_STATUS_BUSY_BIT   0x80

#define GPS_BUF_SIZE            100
#define GPS_RMC_TIMEOUT_MS      2000UL
#define SENSOR_READ_INTERVAL_MS 10000
#define CONFIG_INPUT_TIMEOUT_MS 10000UL
#define CONFIG_MAX_SECONDS      3600UL

/* ---- Ajout manuel : timestamp incremental avec resynchronisation GPS ----
   Au lieu de refaire tout le calcul GPS_ToUnixTimestamp() a chaque lecture,
   on part d'une valeur initiale prise sur le GPS puis on utilise l'increment
   configure au demarrage. La periode de collecte et l'ecart GPS tolere sont
   egalement configurables. Une trame RMC plus vieille que
   GPS_RMC_TIMEOUT_MS est ignoree. */
#define TIMESTAMP_RESYNC_THRESHOLD_S   2U
#define TIMESTAMP_INCREMENT_S          (SENSOR_READ_INTERVAL_MS / 1000UL)   /* 10 s */

uint32_t g_runningTimestamp = 0;
uint8_t  g_timestampInitOK  = 0;   /* passe a 1 des la premiere synchro GPS reussie */
uint32_t g_timestampIncrementS = TIMESTAMP_INCREMENT_S;
uint32_t g_collectionIntervalMs = SENSOR_READ_INTERVAL_MS;
uint32_t g_timestampResyncThresholdS = TIMESTAMP_RESYNC_THRESHOLD_S;
/* ---- Fin timestamp incremental ---- */

/* ---- Ajout manuel : data.csv, fichier texte a taille fixe (meme logique
   que boot.bin/telem.bin : en-tete integree + ecriture directe a l'offset).
   Contient les memes donnees que telem.bin (timestamp + bootCount inclus),
   juste sous forme lisible pour verification rapide sans script Python. ---- */
#define CSV_LOG_FILE             "data.csv"
#define CSV_LOG_SIZE_BYTES       (10UL * 1024UL)
#define CSV_LINE_WIDTH           160UL   /* largeur fixe de chaque ligne, \r\n inclus */
#define CSV_HEADER_SIZE          (sizeof(uint32_t))   /* writeIndex uniquement */
#define CSV_LEGEND_SIZE          CSV_LINE_WIDTH       /* 1 ligne de legende, ecrite une seule fois */
#define CSV_DATA_OFFSET          (CSV_HEADER_SIZE + CSV_LEGEND_SIZE)
#define CSV_MAX_RECORDS          ((CSV_LOG_SIZE_BYTES - CSV_DATA_OFFSET) / CSV_LINE_WIDTH)

uint32_t g_csvWriteIdx = 0;
/* ---- Fin data.csv taille fixe ---- */

/* ---- Ajout manuel : fichiers binaires statiques de taille fixe (spec encadrant) ---- */
#define KILO_OCTETS              1024UL
#define BOOT_LOG_FILE            "boot.bin"
#define BOOT_LOG_SIZE_BYTES      (10UL * KILO_OCTETS)
#define BOOT_FILE_MAGIC          0x424F4F54UL
#define BOOT_FILE_VERSION        2UL
#define TELEM_LOG_FILE           "telem.bin"
#define TELEM_LOG_SIZE_BYTES     (10UL * KILO_OCTETS)

/* Enregistrement boot : contexte du demarrage et configuration saisie. */
typedef struct __attribute__((packed))
{
    uint32_t timestamp;
    uint32_t bootCount;
    uint32_t timestampIncrementS;
    uint32_t collectionIntervalS;
    uint32_t gpsToleranceS;
} BootRecord;


typedef struct __attribute__((packed))
{
    uint32_t timestamp;             /* epoch Unix (calcule depuis date/heure GPS), 0 si pas de fix */
    uint32_t uptimeInS;              /* secondes ecoulees depuis le boot (HAL_GetTick()/1000)      */
    uint32_t bootCount;              /* nombre de demarrages depuis toujours (persiste sur SD)     */
    uint32_t lastResetCause;         /* copie brute de RCC->RSR au demarrage                       */
    uint32_t tempMcu;                /* code brut ADC3 (capteur temp interne STM32), 0..65535      */
    uint32_t tempExt;                /* code brut AHT30 temperature (raw_temperature), 0..1048575  */
    uint32_t humiditeext;            /* code brut AHT30 humidite (raw_humidity), 0..1048575        */
    uint32_t gpsUtcTime;             /* format HHMMSS, ex: 233704                                  */
    uint32_t gpsUtcTimeFraction;     /* partie decimale du temps NMEA, en millisecondes            */
    uint8_t  gpsFixQual;             /* qualite du fix : 0=aucun,1=GPS,2=DGPS (issu de $GPGGA)     */
    float    gpsLatitude;
    float    gpsLongitude;
    float    gpsAltitudeMeters;      /* altitude en metres (issu de $GPGGA)                        */
    float    gpsGroundSpeed;
    uint32_t gpsNumOfSatsTracked;    /* satellites utilises pour le calcul (issu de $GPGGA)        */
    uint32_t gpsNumOfSatsInView;     /* satellites visibles au total (issu de $GPGSV)              */
    float    gpsHDilutionOfPos;      /* HDOP, dilution horizontale de precision (issu de $GPGGA)   */
    float    gpsGeoid;               /* separation du geoide, en metres (issu de $GPGGA)           */
} FC_GeneralTelemetry;

/* En-tete integre au debut de chaque fichier (pas de fichier .dat separe).
   boot.bin  = [BootFileHeader][BootRecord x N]
   telem.bin = [TelemFileHeader][FC_GeneralTelemetry x M] */
typedef struct __attribute__((packed))
{
    uint32_t magic;        /* BOOT_FILE_MAGIC */
    uint32_t version;      /* BOOT_FILE_VERSION */
    uint32_t bootCount;    /* compteur total de demarrages, ne boucle jamais */
    uint32_t writeIndex;   /* prochain emplacement a ecrire (boucle sur lui-meme) */
} BootFileHeader;

typedef struct __attribute__((packed))
{
    uint32_t writeIndex;   /* prochain emplacement a ecrire (boucle sur lui-meme) */
} TelemFileHeader;

#define BOOT_HEADER_SIZE         (sizeof(BootFileHeader))
#define TELEM_HEADER_SIZE        (sizeof(TelemFileHeader))
#define BOOT_HEADER_IDX_OFFSET   12  /* position de writeIndex dans BootFileHeader  */
#define TELEM_HEADER_IDX_OFFSET  0   /* position de writeIndex dans TelemFileHeader */

#define BOOT_RECORD_SIZE         (sizeof(BootRecord))
#define BOOT_MAX_RECORDS         ((BOOT_LOG_SIZE_BYTES - BOOT_HEADER_SIZE) / BOOT_RECORD_SIZE)
#define TELEM_RECORD_SIZE        (sizeof(FC_GeneralTelemetry))
#define TELEM_MAX_RECORDS        ((TELEM_LOG_SIZE_BYTES - TELEM_HEADER_SIZE) / TELEM_RECORD_SIZE)

uint32_t g_bootCount = 0;
uint32_t g_lastResetCause = 0;
uint32_t g_bootWriteIdx = 0;
uint32_t g_telemWriteIdx = 0;

/* Derniers codes bruts captures par les fonctions de lecture capteur */
uint32_t g_lastMcuAdcRaw = 0;
uint32_t g_lastAhtRawTemp = 0;
uint32_t g_lastAhtRawHumidity = 0;
/* ---- Fin fichiers binaires statiques ---- */

/* Adresses de calibration usine du capteur temperature interne (STM32H7) */
#define TEMPSENSOR_CAL1_ADDR    ((uint16_t*)0x1FF1E820UL)  /* valeur ADC a 30 degC  */
#define TEMPSENSOR_CAL2_ADDR    ((uint16_t*)0x1FF1E840UL)  /* valeur ADC a 110 degC */
#define TEMPSENSOR_CAL1_TEMP    30.0f
#define TEMPSENSOR_CAL2_TEMP    110.0f

uint8_t gps_rx_byte;
char gps_buffer[GPS_BUF_SIZE];
uint8_t gps_index = 0;

/* ---- File d'attente circulaire des trames NMEA recues (evite l'ecrasement) ----
   Avant : un seul emplacement (gps_sentence) + un flag (gps_sentence_ready).
   Probleme : si la boucle principale est occupee (ecriture SD, I2C, ADC...)
   pendant qu'un "paquet" de plusieurs trames GPS arrive, chaque nouvelle
   trame ecrasait la precedente avant meme d'etre lue -> des trames (dont
   potentiellement $GPRMC) pouvaient etre perdues silencieusement.
   Solution : plusieurs emplacements en file d'attente (FIFO). */
#define GPS_QUEUE_LEN            6

char gps_sentence_queue[GPS_QUEUE_LEN][GPS_BUF_SIZE];
volatile uint8_t gps_queue_head = 0;    /* prochain emplacement a lire (boucle principale) */
volatile uint8_t gps_queue_tail = 0;    /* prochain emplacement a ecrire (interruption)    */
volatile uint8_t gps_queue_count = 0;   /* nombre de trames actuellement en attente        */
/* ---- Fin file d'attente GPS ---- */

typedef struct {
    float latitude;
    float longitude;
    float speed_kmh;
    uint8_t hour, minute, second;
    uint16_t time_frac_ms;   /* partie decimale de hhmmss.sss, en millisecondes (0-999) */
    uint8_t day, month, year;
    uint8_t valid;

    /* ---- Ajouts pour $GPGGA / $GPGSV ---- */
    uint8_t  fix_qual;       /* 0=pas de fix, 1=GPS, 2=DGPS (champ 6 de GGA)          */
    uint32_t num_sats_used;  /* nombre de satellites utilises dans le calcul (GGA)    */
    float    hdop;           /* dilution horizontale de precision (GGA)               */
    float    altitude_m;     /* altitude au-dessus du niveau de la mer, en m (GGA)     */
    float    geoid_m;        /* separation geoide, en m (GGA)                         */
    uint32_t num_sats_view;  /* nombre total de satellites visibles (GSV)             */
} GPS_Data;

GPS_Data gps_data;
uint32_t g_lastRmcTick = 0;
uint8_t  g_rmcReceived = 0;

float temperature = 0.0f;
float humidity = 0.0f;
float mcu_temperature = 0.0f;
/* ---- Fin ajouts GPS/AHT30/ADC ---- */

/* ---- Ajout manuel : regroupement de l'affichage des trames GPS ----
   Avant : chaque trame etait affichee immediatement des qu'elle sortait
   de la file d'attente (RMC ~1x/s ; GGA/GSV non affichees du tout avant),
   ce qui donnait un flot continu, une ligne a la fois.
   Maintenant : toutes les trames (RMC, GGA, GSV...) sont toujours parsees
   en temps reel (aucun changement sur la precision GPS_ParseRMC/GGA/GSV),
   mais leur AFFICHAGE est mis en buffer et differe jusqu'a la prochaine
   collecte configuree, ou toutes les trames accumulees sont imprimees d'un
   coup, puis le buffer est vide. */
#define GPS_LOG_MAX_LINES        60

char    gps_log_buffer[GPS_LOG_MAX_LINES][GPS_BUF_SIZE];
uint8_t gps_log_count = 0;
/* ---- Fin regroupement affichage GPS ---- */

int __io_putchar(int ch)
{
uint8_t temp = (uint8_t)ch;

while(HAL_UART_GetState(&huart3) != HAL_UART_STATE_READY);
HAL_UART_Transmit(&huart3, &temp, sizeof(uint8_t), 100);

return 0;
}
MEDIA_INFORMATION* md;


void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_USART3_UART_Init(void);
static void MX_USB_OTG_FS_PCD_Init(void);
static void MX_SPI5_Init(void);
/* ---- Ajouts manuels ---- */
static void MX_I2C4_Init(void);
static void MX_USART6_UART_Init(void);
static void MX_ADC3_Init(void);
static uint32_t Console_RequestUInt32(const char *label, uint32_t default_value,
                                      uint32_t min_value, uint32_t max_value);
static void RuntimeConfig_Request(void);
void GPS_ParseRMC(char *sentence);
void GPS_ParseGGA(char *sentence);
void GPS_ParseGSV(char *sentence);
static HAL_StatusTypeDef AHT30_Init(void);
static HAL_StatusTypeDef AHT30_ReadData(float *temperature, float *humidity);
static float STM32_ReadInternalTemp(void);
static void CsvFile_Init(uint8_t fs_ready);
static void CSV_FormatFixedLine(char *out, size_t out_size, const FC_GeneralTelemetry *t);
static uint32_t GPS_ToUnixTimestamp(const GPS_Data *d);
static uint32_t Timestamp_Update(const GPS_Data *d);
static void RingFile_ZeroFill(FSFILE *f, uint32_t remaining);
static void BootFile_Init(uint8_t fs_ready);
static void BootFile_WriteConfigRecord(uint32_t timestamp, uint8_t fs_ready);
static void TelemFile_Init(uint8_t fs_ready);
static void RingFile_WriteRecord(const char *filename, uint32_t header_size, uint32_t index_offset_in_header,
                                  const void *record, uint32_t record_size,
                                  uint32_t max_records, uint32_t *write_index, uint8_t fs_ready);
/* ---- Fin ajouts ---- */

/**
  * @brief  Demande un entier sur le terminal USART3.
  *         Entree vide ou absence de reponse : conserve la valeur par defaut.
  */
static uint32_t Console_RequestUInt32(const char *label, uint32_t default_value,
                                      uint32_t min_value, uint32_t max_value)
{
    static uint8_t skip_leading_lf = 0;
    char input[11];
    char *end;
    uint32_t start_tick;
    uint32_t value;
    uint8_t ch;
    uint8_t length = 0;
    uint8_t too_long = 0;

    printf("%s [%lu] (%lu..%lu) : ", label,
           (unsigned long)default_value,
           (unsigned long)min_value,
           (unsigned long)max_value);

    start_tick = HAL_GetTick();
    while ((HAL_GetTick() - start_tick) < CONFIG_INPUT_TIMEOUT_MS)
    {
        if (HAL_UART_Receive(&huart3, &ch, 1, 100) != HAL_OK)
        {
            continue;
        }

        /* Ignore le LF restant lorsqu'un terminal envoie CR+LF. */
        if (skip_leading_lf && length == 0 && ch == '\n')
        {
            skip_leading_lf = 0;
            continue;
        }
        skip_leading_lf = 0;

        if (ch == '\r' || ch == '\n')
        {
            if (ch == '\r')
            {
                skip_leading_lf = 1;
            }
            printf("\r\n");

            if (length == 0)
            {
                printf("  -> valeur par defaut conservee : %lu\r\n",
                       (unsigned long)default_value);
                return default_value;
            }

            input[length] = '\0';
            value = (uint32_t)strtoul(input, &end, 10);
            if (!too_long && *end == '\0' && value >= min_value && value <= max_value)
            {
                return value;
            }

            printf("  -> valeur invalide, valeur par defaut conservee : %lu\r\n",
                   (unsigned long)default_value);
            return default_value;
        }

        if (ch == '\b' || ch == 0x7FU)
        {
            if (length > 0)
            {
                static const uint8_t erase_sequence[3] = {'\b', ' ', '\b'};
                length--;
                HAL_UART_Transmit(&huart3, (uint8_t *)erase_sequence,
                                  sizeof(erase_sequence), 100);
            }
            continue;
        }

        if (ch >= '0' && ch <= '9')
        {
            if (length < sizeof(input) - 1U)
            {
                input[length++] = (char)ch;
                HAL_UART_Transmit(&huart3, &ch, 1, 100);
            }
            else
            {
                too_long = 1;
            }
        }
    }

    printf("\r\n  -> delai expire, valeur par defaut conservee : %lu\r\n",
           (unsigned long)default_value);
    return default_value;
}

/**
  * @brief  Configuration runtime demandee au demarrage via USART3.
  */
static void RuntimeConfig_Request(void)
{
    uint32_t collection_period_s;

    printf("\r\n==== Configuration temporelle (Entree = valeur par defaut) ====\r\n");

    g_timestampIncrementS = Console_RequestUInt32(
        "Increment du timestamp, en secondes",
        TIMESTAMP_INCREMENT_S, 1U, CONFIG_MAX_SECONDS);

    collection_period_s = Console_RequestUInt32(
        "Periode de collecte telemetrie/GPS, en secondes",
        SENSOR_READ_INTERVAL_MS / 1000UL, 1U, CONFIG_MAX_SECONDS);
    g_collectionIntervalMs = collection_period_s * 1000UL;

    g_timestampResyncThresholdS = Console_RequestUInt32(
        "Ecart GPS tolere avant resynchronisation, en secondes",
        TIMESTAMP_RESYNC_THRESHOLD_S, 0U, CONFIG_MAX_SECONDS);

    printf("[CONFIG] increment=%lu s, collecte=%lu s, tolerance=%lu s\r\n",
           (unsigned long)g_timestampIncrementS,
           (unsigned long)collection_period_s,
           (unsigned long)g_timestampResyncThresholdS);
}

/**
  * @brief  Initialise / calibre le capteur AHT30
  */
static HAL_StatusTypeDef AHT30_Init(void)
{
  uint8_t cmd[3] = { AHT30_CMD_INIT, 0x08, 0x00 };
  HAL_StatusTypeDef status;

  HAL_Delay(40);

  status = HAL_I2C_Master_Transmit(&hi2c4, AHT30_ADDR, cmd, 3, HAL_MAX_DELAY);
  if (status != HAL_OK)
  {
    return status;
  }

  HAL_Delay(10);

  return HAL_OK;
}

/**
  * @brief  Declenche une mesure et lit temperature + humidite
  */
static HAL_StatusTypeDef AHT30_ReadData(float *temperature, float *humidity)
{
  uint8_t cmd[3] = { AHT30_CMD_TRIGGER, 0x33, 0x00 };
  uint8_t data[7];
  HAL_StatusTypeDef status;
  uint32_t raw_humidity;
  uint32_t raw_temperature;

  status = HAL_I2C_Master_Transmit(&hi2c4, AHT30_ADDR, cmd, 3, HAL_MAX_DELAY);
  if (status != HAL_OK)
  {
    return status;
  }

  HAL_Delay(80);

  status = HAL_I2C_Master_Receive(&hi2c4, AHT30_ADDR, data, 7, HAL_MAX_DELAY);
  if (status != HAL_OK)
  {
    return status;
  }

  if (data[0] & AHT30_STATUS_BUSY_BIT)
  {
    return HAL_BUSY;
  }

  raw_humidity = ((uint32_t)data[1] << 12) | ((uint32_t)data[2] << 4) | (data[3] >> 4);
  raw_temperature = ((uint32_t)(data[3] & 0x0F) << 16) | ((uint32_t)data[4] << 8) | data[5];

  /* Sauvegarde des codes bruts pour le journal binaire (telem.bin) */
  g_lastAhtRawHumidity = raw_humidity;
  g_lastAhtRawTemp = raw_temperature;

  *humidity = ((float)raw_humidity / 1048576.0f) * 100.0f;
  *temperature = ((float)raw_temperature / 1048576.0f) * 200.0f - 50.0f;

  return HAL_OK;
}

/**
  * @brief  Formate un enregistrement telemetrie complet en une ligne texte de
  *         largeur FIXE (CSV_LINE_WIDTH octets, \r\n inclus), avec des champs
  *         a largeur constante (completes par des espaces) pour permettre
  *         l'ecriture directe a un offset fixe dans data.csv, comme pour un
  *         fichier binaire. Champs identiques a FC_GeneralTelemetry (donc
  *         inclut timestamp + bootCount, pas besoin d'un fichier separe).
  */
static void CSV_FormatFixedLine(char *out, size_t out_size, const FC_GeneralTelemetry *t)
{
    int n;
    size_t pad_upto;

    n = snprintf(out, out_size,
        "%10lu,%10lu,%10lu,0x%08lX,%5lu,%7lu,%7lu,%6lu,%3lu,%1u,%+11.6f,%+11.6f,%+9.2f,%+8.2f,%3lu,%3lu,%7.2f,%8.2f",
        (unsigned long)t->timestamp, (unsigned long)t->uptimeInS, (unsigned long)t->bootCount,
        (unsigned long)t->lastResetCause, (unsigned long)t->tempMcu, (unsigned long)t->tempExt,
        (unsigned long)t->humiditeext, (unsigned long)t->gpsUtcTime, (unsigned long)t->gpsUtcTimeFraction,
        (unsigned)t->gpsFixQual, t->gpsLatitude, t->gpsLongitude, t->gpsAltitudeMeters, t->gpsGroundSpeed,
        (unsigned long)t->gpsNumOfSatsTracked, (unsigned long)t->gpsNumOfSatsInView,
        t->gpsHDilutionOfPos, t->gpsGeoid);

    if (n < 0)
    {
        n = 0;
    }

    /* Complete avec des espaces jusqu'a (largeur fixe - 2, pour laisser la place a \r\n) */
    pad_upto = (out_size >= 3) ? (out_size - 3) : 0;
    if ((size_t)n > pad_upto)
    {
        n = (int)pad_upto;   /* securite : tronque si jamais un champ depasse (ne devrait pas arriver) */
    }
    while ((size_t)n < pad_upto)
    {
        out[n++] = ' ';
    }
    out[n++] = '\r';
    out[n++] = '\n';
    out[n] = '\0';
}

/**
  * @brief  Initialise data.csv : le cree (en-tete + ligne de legende + zone de
  *         donnees a taille fixe) s'il n'existe pas encore, et recharge l'index
  *         d'ecriture courant depuis son en-tete. Meme principe que boot.bin/
  *         telem.bin : aucun fichier separe necessaire.
  */
static void CsvFile_Init(uint8_t fs_ready)
{
    FSFILE *f;
    uint32_t idx = 0;

    g_csvWriteIdx = 0;

    if (!fs_ready)
    {
        return;
    }

    f = FSfopen(CSV_LOG_FILE, "r+");
    if (f == NULL)
    {
        char legend[CSV_LINE_WIDTH + 1];
        char blank[CSV_LINE_WIDTH + 1];
        uint32_t k;
        int n;

        f = FSfopen(CSV_LOG_FILE, "w");
        if (f == NULL)
        {
            printf("[ERR]  Impossible de creer %s\r\n", CSV_LOG_FILE);
            return;
        }

        /* En-tete binaire (writeIndex = 0) */
        FSfwrite(&idx, sizeof(idx), 1, f);

        /* Ligne de legende, ecrite une seule fois, jamais ecrasee par la suite.
           NOTE : noms de colonnes raccourcis pour tenir dans la largeur fixe
           d'une ligne (158 caracteres utiles max, CSV_LINE_WIDTH-2 pour le \r\n) */
        n = snprintf(legend, sizeof(legend),
            "timestamp,uptimeInS,bootCount,lastResetCause,tempMcuRaw,tempExtRaw,humidRaw,"
            "gpsUtcTime,gpsUtcFrac,fixQual,lat,lon,altM,spdKmh,satsTrk,satsView,HDOP,geoid");
        if (n < 0) n = 0;
        /* Securite anti-debordement : si jamais le texte etait trop long, on le
           tronque au budget disponible AVANT d'ecrire le padding et le \r\n
           (evite d'ecrire hors des limites du tableau 'legend') */
        if ((size_t)n > CSV_LINE_WIDTH - 2)
        {
            n = (int)(CSV_LINE_WIDTH - 2);
        }
        while ((size_t)n < CSV_LINE_WIDTH - 2) legend[n++] = ' ';
        legend[n++] = '\r'; legend[n++] = '\n';
        FSfwrite(legend, sizeof(char), CSV_LINE_WIDTH, f);

        /* Zone de donnees : lignes vides (espaces + CRLF), plus lisible que des zeros bruts */
        memset(blank, ' ', CSV_LINE_WIDTH);
        blank[CSV_LINE_WIDTH - 2] = '\r';
        blank[CSV_LINE_WIDTH - 1] = '\n';
        for (k = 0; k < CSV_MAX_RECORDS; k++)
        {
            FSfwrite(blank, sizeof(char), CSV_LINE_WIDTH, f);
        }
        FSfclose(f);

        f = FSfopen(CSV_LOG_FILE, "r+");
        if (f == NULL)
        {
            printf("[ERR]  Impossible de rouvrir %s\r\n", CSV_LOG_FILE);
            return;
        }
    }

    FSfseek(f, 0, SEEK_SET);
    FSfread(&idx, sizeof(idx), 1, f);
    g_csvWriteIdx = idx % CSV_MAX_RECORDS;
    FSfclose(f);
}

/**
  * @brief  Pre-remplit de zeros un fichier depuis la position courante jusqu'a
  *         atteindre 'remaining' octets ecrits au total (utilise a la creation).
  */
static void RingFile_ZeroFill(FSFILE *f, uint32_t remaining)
{
    uint8_t zero_buf[64] = {0};
    while (remaining > 0)
    {
        uint32_t chunk = (remaining > sizeof(zero_buf)) ? (uint32_t)sizeof(zero_buf) : remaining;
        FSfwrite(zero_buf, sizeof(uint8_t), chunk, f);
        remaining -= chunk;
    }
}

/**
  * @brief  Initialise boot.bin : le cree (en-tete + zone de donnees a zero) s'il
  *         n'existe pas encore, incremente le compteur de demarrages contenu
  *         dans son en-tete, et recharge l'index d'ecriture courant.
  *         Aucun fichier separe n'est necessaire : tout est dans boot.bin.
  */
static void BootFile_Init(uint8_t fs_ready)
{
    typedef struct __attribute__((packed))
    {
        uint32_t bootCount;
        uint32_t writeIndex;
    } LegacyBootFileHeader;

    FSFILE *f;
    BootFileHeader hdr;
    LegacyBootFileHeader legacy_hdr;
    unsigned int nread;
    uint32_t preserved_boot_count = 0;
    uint8_t create_new_format = 0;

    g_bootCount = 1;
    g_bootWriteIdx = 0;

    if (!fs_ready)
    {
        return;
    }

    f = FSfopen(BOOT_LOG_FILE, "r+");
    if (f == NULL)
    {
        create_new_format = 1;
        printf("[DEBUG] %s absent : creation au format v%lu\r\n",
               BOOT_LOG_FILE, (unsigned long)BOOT_FILE_VERSION);
    }
    else
    {
        FSfseek(f, 0, SEEK_SET);
        nread = FSfread(&hdr, sizeof(hdr), 1, f);

        if (nread != 1 ||
            hdr.magic != BOOT_FILE_MAGIC ||
            hdr.version != BOOT_FILE_VERSION)
        {
            /* Ancien format : ses deux premiers uint32_t sont bootCount et
               writeIndex. On conserve le compteur avant de recreer le fichier
               avec la nouvelle taille d'enregistrement. */
            FSfseek(f, 0, SEEK_SET);
            if (FSfread(&legacy_hdr, sizeof(legacy_hdr), 1, f) == 1)
            {
                preserved_boot_count = legacy_hdr.bootCount;
            }
            FSfclose(f);
            f = NULL;
            create_new_format = 1;

            printf("[BOOT] Ancien format detecte : migration vers v%lu, bootCount=%lu conserve\r\n",
                   (unsigned long)BOOT_FILE_VERSION,
                   (unsigned long)preserved_boot_count);
        }
        else
        {
            printf("[DEBUG] %s format v%lu reutilise\r\n",
                   BOOT_LOG_FILE, (unsigned long)hdr.version);
        }
    }

    if (create_new_format)
    {
        f = FSfopen(BOOT_LOG_FILE, "w");
        if (f == NULL)
        {
            printf("[ERR]  Impossible de creer %s\r\n", BOOT_LOG_FILE);
            return;
        }

        hdr.magic = BOOT_FILE_MAGIC;
        hdr.version = BOOT_FILE_VERSION;
        hdr.bootCount = preserved_boot_count;
        hdr.writeIndex = 0;
        FSfwrite(&hdr, sizeof(hdr), 1, f);
        RingFile_ZeroFill(f, BOOT_LOG_SIZE_BYTES - BOOT_HEADER_SIZE);
        FSfclose(f);

        f = FSfopen(BOOT_LOG_FILE, "r+");
        if (f == NULL)
        {
            printf("[ERR]  Impossible de rouvrir %s\r\n", BOOT_LOG_FILE);
            return;
        }
    }

    FSfseek(f, 0, SEEK_SET);
    nread = FSfread(&hdr, sizeof(hdr), 1, f);
    if (nread != 1 ||
        hdr.magic != BOOT_FILE_MAGIC ||
        hdr.version != BOOT_FILE_VERSION)
    {
        printf("[ERR]  En-tete %s invalide apres initialisation\r\n", BOOT_LOG_FILE);
        FSfclose(f);
        return;
    }

    hdr.bootCount += 1;
    g_bootCount = hdr.bootCount;
    g_bootWriteIdx = hdr.writeIndex % BOOT_MAX_RECORDS;

    printf("[BOOT] bootCount=%lu  writeIndex=%lu  format=v%lu\r\n",
           (unsigned long)g_bootCount,
           (unsigned long)g_bootWriteIdx,
           (unsigned long)hdr.version);

    /* Reecrit immediatement l'en-tete avec le nouveau compteur de demarrages */
    FSfseek(f, 0, SEEK_SET);
    FSfwrite(&hdr, sizeof(hdr), 1, f);
    FSfclose(f);
}

/**
  * @brief  Ajoute dans boot.bin un enregistrement contenant la configuration
  *         temporelle saisie au demarrage.
  */
static void BootFile_WriteConfigRecord(uint32_t timestamp, uint8_t fs_ready)
{
    BootRecord bootrec;

    bootrec.timestamp = timestamp;
    bootrec.bootCount = g_bootCount;
    bootrec.timestampIncrementS = g_timestampIncrementS;
    bootrec.collectionIntervalS = g_collectionIntervalMs / 1000UL;
    bootrec.gpsToleranceS = g_timestampResyncThresholdS;

    RingFile_WriteRecord(BOOT_LOG_FILE, BOOT_HEADER_SIZE, BOOT_HEADER_IDX_OFFSET,
                         &bootrec, BOOT_RECORD_SIZE,
                         BOOT_MAX_RECORDS, &g_bootWriteIdx, fs_ready);
}

/**
  * @brief  Initialise telem.bin : le cree (en-tete + zone de donnees a zero) s'il
  *         n'existe pas encore, et recharge l'index d'ecriture courant depuis
  *         son en-tete. Aucun fichier separe n'est necessaire.
  */
static void TelemFile_Init(uint8_t fs_ready)
{
    FSFILE *f;
    TelemFileHeader hdr;

    g_telemWriteIdx = 0;

    if (!fs_ready)
    {
        return;
    }

    f = FSfopen(TELEM_LOG_FILE, "r+");
    if (f == NULL)
    {
        f = FSfopen(TELEM_LOG_FILE, "w");
        if (f == NULL)
        {
            printf("[ERR]  Impossible de creer %s\r\n", TELEM_LOG_FILE);
            return;
        }

        hdr.writeIndex = 0;
        FSfwrite(&hdr, sizeof(hdr), 1, f);
        RingFile_ZeroFill(f, TELEM_LOG_SIZE_BYTES - TELEM_HEADER_SIZE);
        FSfclose(f);

        f = FSfopen(TELEM_LOG_FILE, "r+");
        if (f == NULL)
        {
            printf("[ERR]  Impossible de rouvrir %s\r\n", TELEM_LOG_FILE);
            return;
        }
    }

    FSfseek(f, 0, SEEK_SET);
    FSfread(&hdr, sizeof(hdr), 1, f);
    g_telemWriteIdx = hdr.writeIndex % TELEM_MAX_RECORDS;
    FSfclose(f);
}

/**
  * @brief  Convertit une date/heure GPS (UTC) en timestamp Unix (secondes depuis 1970).
  *         Calcul valable pour les annees 1970-2099 (annees bissextiles standard).
  *         NOTE : ce calcul complet (boucle sur les annees) n'est desormais
  *         appele que par Timestamp_Update(), et seulement quand un fix GPS
  *         est disponible (pour comparaison/resynchronisation), plus a chaque
  *         lecture capteur.
  */
static uint32_t GPS_ToUnixTimestamp(const GPS_Data *d)
{
    static const uint16_t days_before_month[12] = {0,31,59,90,120,151,181,212,243,273,304,334};
    uint32_t year = 2000U + d->year;
    uint32_t days = 0;
    uint32_t y;

    for (y = 1970; y < year; y++)
    {
        if ((y % 4 == 0 && y % 100 != 0) || (y % 400 == 0))
        {
            days += 366;
        }
        else
        {
            days += 365;
        }
    }

    days += days_before_month[d->month - 1];
    if (d->month > 2 && ((year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)))
    {
        days += 1;
    }
    days += (d->day - 1);

    return (uint32_t)(days * 86400UL + (uint32_t)d->hour * 3600UL
                       + (uint32_t)d->minute * 60UL + (uint32_t)d->second);
}

/**
  * @brief  Gere le timestamp de maniere incrementale.
  *
  *         - Au tout premier fix GPS valide recu, g_runningTimestamp est
  *           initialise directement a la valeur GPS (conversion complete,
  *           une seule fois).
  *         - A chaque appel suivant, au lieu de refaire tout le calcul
  *           GPS_ToUnixTimestamp(), on ajoute g_timestampIncrementS
  *           (configure au demarrage) a la derniere valeur connue.
  *         - Si un fix GPS est present, on calcule quand meme la valeur GPS
  *           de reference et on la compare a la valeur locale accumulee :
  *           si l'ecart depasse g_timestampResyncThresholdS (configure au
  *           demarrage), on se resynchronise directement sur le GPS.
  *         - Si aucun fix n'est disponible, on continue simplement d'incre-
  *           menter localement (pas de remise a zero).
  *
  * @param  d: pointeur vers les donnees GPS courantes (peut etre invalide)
  * @retval Le timestamp Unix a utiliser pour l'enregistrement courant
  */
static uint32_t Timestamp_Update(const GPS_Data *d)
{
    uint32_t gps_ts;
    uint8_t gps_is_fresh;
    int32_t diff = 0;

    /* d->valid conserve la valeur de la derniere trame RMC. Si le GPS est
       debranche, aucune nouvelle trame ne vient la remettre a zero : il faut
       donc aussi verifier que cette trame a ete recue recemment. */
    gps_is_fresh = (uint8_t)(d != NULL &&
                             g_rmcReceived &&
                             ((HAL_GetTick() - g_lastRmcTick) <= GPS_RMC_TIMEOUT_MS));

    // Initialisation obligatoire au tout premier démarrage pour donner un point de départ
    if (gps_is_fresh && d->valid && !g_timestampInitOK)
    {
        g_runningTimestamp = GPS_ToUnixTimestamp(d);
        g_timestampInitOK = 1;
        printf("[TS]   Initialisation initiale depuis le GPS : %lu\r\n", (unsigned long)g_runningTimestamp);
        return g_runningTimestamp;
    }

    // 1. If GPS isn't fixed add to the timestamp 10s regardless
    if (!gps_is_fresh || !d->valid)
    {
        if (g_timestampInitOK)
        {
            g_runningTimestamp += g_timestampIncrementS;
            printf("[TS]   GPS absent/non fixe - Increment local uniquement (+%lu s) : %lu\r\n",
                   (unsigned long)g_timestampIncrementS,
                   (unsigned long)g_runningTimestamp);
        }
    }
    else // Une trame GPS recente indique un fix valide
    {
        gps_ts = GPS_ToUnixTimestamp(d);

        // On projette la valeur attendue pour ce cycle afin de mesurer le vrai écart
        uint32_t local_attendu = g_runningTimestamp + g_timestampIncrementS;

        // Calcul de l'écart absolu par rapport au temps attendu
        diff = (int32_t)(gps_ts - local_attendu);
        if (diff < 0)
        {
            diff = -diff;
        }

        // Si l'ecart depasse la tolerance configuree, reprendre le temps GPS
        if ((uint32_t)diff > g_timestampResyncThresholdS)
        {
            printf("[TS]   ÉCART DIRECT ! local_attendu=%lu   gps=%lu   ecart=%ld s  -> RESYNCHRO\r\n",
                   (unsigned long)local_attendu, (unsigned long)gps_ts, (long)diff);

            g_runningTimestamp = gps_ts;
        }
        // 3. else if all not true (meaning the gps is fixed and the delay is negligeable) add a 10 s to the timestamp
        else
        {
            g_runningTimestamp = local_attendu;

            printf("[TS]   GPS fixe & ecart negligeable - Increment normal (+%lu s) : %lu   gps=%lu   ecart=%ld s\r\n",
                   (unsigned long)g_timestampIncrementS,
                   (unsigned long)g_runningTimestamp, (unsigned long)gps_ts, (long)diff);
        }
    }

    return g_runningTimestamp;
}



/**
  * @brief  Ecrit un enregistrement de taille fixe dans un fichier circulaire,
  *         juste apres son en-tete. Met aussi a jour le champ writeIndex dans
  *         l'en-tete du fichier (a l'offset indique) pour qu'il survive au
  *         prochain redemarrage, sans avoir besoin d'un fichier separe.
  * @param  filename: nom du fichier (deja cree/initialise par *_Init())
  * @param  header_size: taille totale de l'en-tete (BOOT_HEADER_SIZE ou TELEM_HEADER_SIZE)
  * @param  index_offset_in_header: position du champ writeIndex dans l'en-tete
  * @param  record: pointeur vers l'enregistrement a ecrire
  * @param  record_size: taille de l'enregistrement
  * @param  max_records: nombre max d'enregistrements (apres l'en-tete)
  * @param  write_index: index courant, mis a jour (boucle automatiquement)
  */
static void RingFile_WriteRecord(const char *filename, uint32_t header_size, uint32_t index_offset_in_header,
                                  const void *record, uint32_t record_size,
                                  uint32_t max_records, uint32_t *write_index, uint8_t fs_ready)
{
    FSFILE *f;

    if (!fs_ready)
    {
        return;
    }

    f = FSfopen(filename, "r+");
    if (f == NULL)
    {
        printf("[ERR]  Impossible d'ouvrir %s en ecriture\r\n", filename);
        return;
    }

    FSfseek(f, (long)(header_size + (*write_index) * record_size), SEEK_SET);
    FSfwrite(record, 1, record_size, f);

    *write_index = (*write_index + 1) % max_records;

    /* Met a jour le champ writeIndex directement dans l'en-tete du fichier */
    FSfseek(f, (long)index_offset_in_header, SEEK_SET);
    FSfwrite(write_index, sizeof(uint32_t), 1, f);

    FSfclose(f);
}

/**
  * @brief  Lit la temperature interne du STM32 via ADC3 (canal capteur temp)
  * @retval Temperature en degres Celsius, ou -999.0f en cas d'erreur
  */
static float STM32_ReadInternalTemp(void)
{
  uint32_t raw;
  float cal1 = (float)(*TEMPSENSOR_CAL1_ADDR);
  float cal2 = (float)(*TEMPSENSOR_CAL2_ADDR);

  if (HAL_ADC_Start(&hadc3) != HAL_OK)
  {
    return -999.0f;
  }

  if (HAL_ADC_PollForConversion(&hadc3, 10) != HAL_OK)
  {
    HAL_ADC_Stop(&hadc3);
    return -999.0f;
  }

  raw = HAL_ADC_GetValue(&hadc3);
  HAL_ADC_Stop(&hadc3);

  /* Sauvegarde du code brut pour le journal binaire (telem.bin) */
  g_lastMcuAdcRaw = raw;

  return ((TEMPSENSOR_CAL2_TEMP - TEMPSENSOR_CAL1_TEMP) / (cal2 - cal1))
         * ((float)raw - cal1) + TEMPSENSOR_CAL1_TEMP;
}

/**
  * @brief  Parse une trame NMEA $GPRMC ou $GNRMC et remplit gps_data
  */
void GPS_ParseRMC(char *sentence)
{
    char *p = sentence;
    int field_index = 0;
    char field[20];
    int f_idx = 0;

    while (*p)
    {
        if (*p == ',' || *p == '\r' || *p == '\n' || *p == '*')
        {
            field[f_idx] = '\0';

            switch (field_index)
            {
                case 1: // Heure hhmmss.sss
                    if (strlen(field) >= 6) {
                        char h[3] = {field[0], field[1], 0};
                        char m[3] = {field[2], field[3], 0};
                        char s[3] = {field[4], field[5], 0};
                        gps_data.hour   = atoi(h);
                        gps_data.minute = atoi(m);
                        gps_data.second = atoi(s);

                        /* Partie decimale optionnelle apres le point, ex: ".00" ou ".123" */
                        gps_data.time_frac_ms = 0;
                        if (strlen(field) > 7 && field[6] == '.')
                        {
                            char frac[4] = {0};
                            uint8_t k;
                            for (k = 0; k < 3 && field[7 + k] != '\0'; k++)
                            {
                                frac[k] = field[7 + k];
                            }
                            gps_data.time_frac_ms = (uint16_t)atoi(frac);
                        }
                    }
                    break;

                case 2: // Statut A ou V
                    if (strlen(field) > 0) gps_data.valid = (field[0] == 'A');
                    else gps_data.valid = 0;
                    break;

                case 3: // Latitude
                    if (strlen(field) > 0) {
                        float lat_raw = atof(field);
                        int lat_deg = (int)(lat_raw / 100);
                        gps_data.latitude = lat_deg + (lat_raw - lat_deg * 100) / 60.0f;
                    }
                    break;

                case 4: // N / S
                    if (strlen(field) > 0 && field[0] == 'S') {
                        gps_data.latitude = -gps_data.latitude;
                    }
                    break;

                case 5: // Longitude
                    if (strlen(field) > 0) {
                        float lon_raw = atof(field);
                        int lon_deg = (int)(lon_raw / 100);
                        gps_data.longitude = lon_deg + (lon_raw - lon_deg * 100) / 60.0f;
                    }
                    break;

                case 6: // E / W
                    if (strlen(field) > 0 && field[0] == 'W') {
                        gps_data.longitude = -gps_data.longitude;
                    }
                    break;

                case 7: // Vitesse
                    if (strlen(field) > 0) {
                        gps_data.speed_kmh = atof(field) * 1.852f;
                    } else {
                        gps_data.speed_kmh = 0;
                    }
                    break;

                case 9: // Date ddmmyy
                    if (strlen(field) >= 6) {
                        char d[3]  = {field[0], field[1], 0};
                        char mo[3] = {field[2], field[3], 0};
                        char y[3]  = {field[4], field[5], 0};
                        gps_data.day   = atoi(d);
                        gps_data.month = atoi(mo);
                        gps_data.year  = atoi(y);
                    }
                    break;
            }

            field_index++;
            f_idx = 0;
            if (*p == '*' || *p == '\r' || *p == '\n') break;
        }
        else
        {
            if (f_idx < (int)sizeof(field) - 1) {
                field[f_idx++] = *p;
            }
        }
        p++;
    }

    /* Memorise la fraicheur de la trame. Sans cette information, d->valid
       resterait a 1 apres un debranchement et l'ancien temps GPS provoquerait
       une resynchronisation incorrecte. */
    g_lastRmcTick = HAL_GetTick();
    g_rmcReceived = 1;
}

/**
  * @brief  Parse une trame NMEA $GPGGA ou $GNGGA et complete gps_data
  *         avec la qualite du fix, le nombre de satellites utilises,
  *         le HDOP, l'altitude et la separation du geoide.
  */
void GPS_ParseGGA(char *sentence)
{
    char *p = sentence;
    int field_index = 0;
    char field[20];
    int f_idx = 0;

    while (*p)
    {
        if (*p == ',' || *p == '\r' || *p == '\n' || *p == '*')
        {
            field[f_idx] = '\0';

            switch (field_index)
            {
                case 6: /* Qualite du fix : 0=aucun, 1=GPS, 2=DGPS... */
                    gps_data.fix_qual = (uint8_t)atoi(field);
                    break;

                case 7: /* Nombre de satellites utilises pour le calcul */
                    gps_data.num_sats_used = (uint32_t)atoi(field);
                    break;

                case 8: /* HDOP (dilution horizontale de precision) */
                    if (strlen(field) > 0) gps_data.hdop = atof(field);
                    break;

                case 9: /* Altitude au-dessus du niveau de la mer, en metres */
                    if (strlen(field) > 0) gps_data.altitude_m = atof(field);
                    break;

                case 11: /* Separation du geoide, en metres */
                    if (strlen(field) > 0) gps_data.geoid_m = atof(field);
                    break;
            }

            field_index++;
            f_idx = 0;
            if (*p == '*' || *p == '\r' || *p == '\n') break;
        }
        else
        {
            if (f_idx < (int)sizeof(field) - 1) {
                field[f_idx++] = *p;
            }
        }
        p++;
    }
}

/**
  * @brief  Parse une trame NMEA $GPGSV ou $GNGSV et met a jour le nombre
  *         total de satellites visibles dans gps_data. Le champ est repete
  *         a l'identique dans toutes les trames GSV d'un meme cycle, donc
  *         une seule trame suffit pour obtenir la valeur.
  */
void GPS_ParseGSV(char *sentence)
{
    char *p = sentence;
    int field_index = 0;
    char field[20];
    int f_idx = 0;

    while (*p)
    {
        if (*p == ',' || *p == '\r' || *p == '\n' || *p == '*')
        {
            field[f_idx] = '\0';

            if (field_index == 3) /* Nombre total de satellites visibles */
            {
                if (strlen(field) > 0) gps_data.num_sats_view = (uint32_t)atoi(field);
            }

            field_index++;
            f_idx = 0;
            if (*p == '*' || *p == '\r' || *p == '\n') break;
        }
        else
        {
            if (f_idx < (int)sizeof(field) - 1) {
                field[f_idx++] = *p;
            }
        }
        p++;
    }
}

/**
  * @brief  Callback appele a chaque octet recu sur un UART configure en IT.
  *         Empile chaque trame NMEA complete dans la file d'attente circulaire
  *         (au lieu d'ecraser un unique emplacement), pour ne perdre aucune
  *         trame meme si la boucle principale est momentanement occupee.
  */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART6)
    {
        if (gps_rx_byte == '\n')
        {
            gps_buffer[gps_index] = '\0';

            if (gps_queue_count < GPS_QUEUE_LEN)
            {
                strcpy(gps_sentence_queue[gps_queue_tail], gps_buffer);
                gps_queue_tail = (uint8_t)((gps_queue_tail + 1) % GPS_QUEUE_LEN);
                gps_queue_count++;
            }
            /* Si la file est pleine, cette trame est perdue (rare : il faudrait
               que la boucle principale reste bloquee assez longtemps pour
               accumuler GPS_QUEUE_LEN trames sans jamais les consommer) */

            gps_index = 0;
        }
        else if (gps_rx_byte != '\r')
        {
            if (gps_index < GPS_BUF_SIZE - 1)
                gps_buffer[gps_index++] = gps_rx_byte;
        }
        HAL_UART_Receive_IT(&huart6, &gps_rx_byte, 1);
    }
}

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{
uint32_t lastSensorRead = 0;
HAL_StatusTypeDef aht_status;
uint8_t aht_ready;
uint8_t fs_ready;
char csv_line[CSV_LINE_WIDTH + 1];

/* Capture la cause du dernier reset AVANT de la nettoyer (registre RCC->RSR sur H7) */
g_lastResetCause = RCC->RSR;
__HAL_RCC_CLEAR_RESET_FLAGS();

/* Reset de tous les periphériques, init Flash + Systick */
HAL_Init();
SystemClock_Config();
MX_GPIO_Init();
MX_USART3_UART_Init();
MX_USB_OTG_FS_PCD_Init();
MX_SPI5_Init();
/* ---- Ajouts manuels ---- */
MX_I2C4_Init();
MX_USART6_UART_Init();
MX_ADC3_Init();
/* ---- Fin ajouts ---- */

printf("\r\n==== Demarrage du systeme ====\r\n");

/* ---- Demarrage de la reception GPS en interruption ---- */
if (HAL_UART_Receive_IT(&huart6, &gps_rx_byte, 1) != HAL_OK)
{
Error_Handler();
}

/* Demande les trois parametres temporels sur le terminal USART3. */
RuntimeConfig_Request();

/* Les trames arrivees pendant les invites peuvent etre anciennes au moment
  ou la boucle principale commence. On vide la FIFO; la reception IT reste
  active et la prochaine trame GPS complete sera collectee normalement. */
__disable_irq();
gps_queue_head = 0;
gps_queue_tail = 0;
gps_queue_count = 0;
gps_index = 0;
__enable_irq();

/* ---- Detection + initialisation du AHT30 ---- */
aht_ready = (HAL_I2C_IsDeviceReady(&hi2c4, AHT30_ADDR, 5, HAL_MAX_DELAY) == HAL_OK);
if (aht_ready)
{
printf("AHT30 detecte !\r\n");
if (AHT30_Init() == HAL_OK)
{
printf("AHT30 initialise !\r\n");
}
else
{
printf("Erreur d'initialisation AHT30 !\r\n");
aht_ready = 0;
}
}
else
{
printf("AHT30 NON detecte !\r\n");
}

fs_ready = (FSInit() != FALSE);
if (fs_ready)
{
printf("[OK]   Systeme de fichiers initialise\r\n");
}
else
{
printf("[ERR]  Echec initialisation systeme de fichiers (verifie la carte SD !)\r\n");
}

/* Initialise boot.bin (cree si absent, incremente le compteur de demarrages
  contenu dans son en-tete, recharge l'index d'ecriture courant) */
BootFile_Init(fs_ready);
printf("Nombre de demarrages : %lu   Cause du dernier reset : 0x%08lX\r\n",
      (unsigned long)g_bootCount, (unsigned long)g_lastResetCause);

/* Sauvegarde immediatement les trois valeurs saisies. Le timestamp vaut 0
  ici car la premiere synchronisation GPS n'a pas encore eu lieu. */
BootFile_WriteConfigRecord(0, fs_ready);

/* Initialise telem.bin (cree si absent, recharge l'index d'ecriture courant) */
TelemFile_Init(fs_ready);

/* Initialise data.csv (cree si absent, avec sa ligne de legende, recharge
  l'index d'ecriture courant) */
CsvFile_Init(fs_ready);

/* Exactement 3 fichiers sur la carte SD, tous a taille fixe avec en-tete
  integree (aucun fichier .dat separe) : boot.bin, telem.bin, data.csv.
  Les 3 sont geres par la meme logique (RingFile_WriteRecord) : ecriture
  directe a l'offset voulu, pas de reecriture complete du fichier. */

printf("==== Boucle principale ====\r\n");

while (1)
{
/* ============ 1. Traitement GPS (vide toute la file d'attente) ============ */
while (gps_queue_count > 0)
{
char local_sentence[GPS_BUF_SIZE];
uint8_t q_idx;

__disable_irq();
q_idx = gps_queue_head;
strcpy(local_sentence, gps_sentence_queue[q_idx]);
gps_queue_head = (uint8_t)((gps_queue_head + 1) % GPS_QUEUE_LEN);
gps_queue_count--;
__enable_irq();

/* Bufferise la trame BRUTE recue, quel que soit son type
  (RMC, GGA, GSV...), pour un affichage groupe toutes les
  10s (voir bloc 2 plus bas) au lieu d'un affichage immediat
  trame par trame. Le parsing, lui, reste inchange et se
  fait toujours en temps reel, trame par trame. */
if (gps_log_count < GPS_LOG_MAX_LINES)
{
strncpy(gps_log_buffer[gps_log_count], local_sentence, GPS_BUF_SIZE - 1);
gps_log_buffer[gps_log_count][GPS_BUF_SIZE - 1] = '\0';
gps_log_count++;
}
/* Si le buffer est plein (tres improbable en 10s), les trames
  suivantes sont simplement ignorees pour l'affichage (le
  parsing, lui, continue normalement, aucune donnee perdue
  pour les calculs). */

if (strncmp(local_sentence, "$GPRMC", 6) == 0 ||
strncmp(local_sentence, "$GNRMC", 6) == 0)
{
GPS_ParseRMC(local_sentence);
}
else if (strncmp(local_sentence, "$GPGGA", 6) == 0 ||
strncmp(local_sentence, "$GNGGA", 6) == 0)
{
GPS_ParseGGA(local_sentence);
}
else if (strncmp(local_sentence, "$GPGSV", 6) == 0 ||
strncmp(local_sentence, "$GNGSV", 6) == 0 ||
strncmp(local_sentence, "$GLGSV", 6) == 0)
{
GPS_ParseGSV(local_sentence);
}
}

/* ============ 2. Collecte capteurs/GPS + ecriture telemetrie ============ */
if ((HAL_GetTick() - lastSensorRead) >= g_collectionIntervalMs)
{
lastSensorRead = HAL_GetTick();

/* Affiche d'un coup toutes les trames GPS (RMC, GGA, GSV...)
  accumulees depuis la derniere lecture (au lieu d'une trame
  affichee chaque seconde), puis vide le buffer. */
if (gps_log_count > 0)
{
uint8_t i;
printf("[NMEA] %u trame(s) recue(s) depuis %lu ms :\r\n",
      gps_log_count, (unsigned long)g_collectionIntervalMs);
for (i = 0; i < gps_log_count; i++)
{
printf("[NMEA] %s\r\n", gps_log_buffer[i]);
}
gps_log_count = 0;
}
else
{
printf("[NMEA] Aucune trame GPS recue depuis %lu ms\r\n",
      (unsigned long)g_collectionIntervalMs);
}

if (aht_ready)
{
aht_status = AHT30_ReadData(&temperature, &humidity);
if (aht_status == HAL_OK)
{
printf("Temperature : %.2f C   Humidite : %.2f %%RH\r\n", temperature, humidity);
}
else
{
printf("[ERR]  Lecture AHT30 echouee\r\n");
}
}
else
{
aht_status = HAL_ERROR;
}

/* Lecture de la temperature interne du STM32 (toujours disponible) */
mcu_temperature = STM32_ReadInternalTemp();
printf("Temp MCU interne : %.2f C\r\n", mcu_temperature);

{
/* ---- Construction de l'enregistrement telemetrie complet (structure encadrant) ----
  Utilise pour telem.bin ET data.csv (memes donnees, deux formats) */
FC_GeneralTelemetry telem;

/* Timestamp incremental : initialise une seule fois depuis le GPS, puis
  utilise l'increment et la tolerance configures au demarrage. */
telem.timestamp         = Timestamp_Update(&gps_data);
telem.uptimeInS        = HAL_GetTick() / 1000UL;
telem.bootCount        = g_bootCount;
telem.lastResetCause   = g_lastResetCause;

/* Codes bruts, avant conversion physique (conversion faite cote Python) */
telem.tempMcu          = g_lastMcuAdcRaw;
telem.tempExt          = (aht_status == HAL_OK) ? g_lastAhtRawTemp : 0;
telem.humiditeext      = (aht_status == HAL_OK) ? g_lastAhtRawHumidity : 0;

telem.gpsUtcTime = gps_data.valid
? ((uint32_t)gps_data.hour * 10000UL + (uint32_t)gps_data.minute * 100UL + (uint32_t)gps_data.second)
: 0;
telem.gpsUtcTimeFraction = gps_data.valid ? gps_data.time_frac_ms : 0;
telem.gpsFixQual       = gps_data.fix_qual;   /* qualite reelle, issue de $GPGGA */
telem.gpsLatitude      = gps_data.valid ? gps_data.latitude : 0.0f;
telem.gpsLongitude     = gps_data.valid ? gps_data.longitude : 0.0f;
telem.gpsAltitudeMeters = gps_data.altitude_m;
telem.gpsGroundSpeed   = gps_data.valid ? gps_data.speed_kmh : 0.0f;
telem.gpsNumOfSatsTracked = gps_data.num_sats_used;
telem.gpsNumOfSatsInView  = gps_data.num_sats_view;
telem.gpsHDilutionOfPos   = gps_data.hdop;
telem.gpsGeoid            = gps_data.geoid_m;

/* ---- boot.bin : conserve aussi la configuration active ---- */
BootFile_WriteConfigRecord(telem.timestamp, fs_ready);

/* ---- telem.bin ---- */
RingFile_WriteRecord(TELEM_LOG_FILE, TELEM_HEADER_SIZE, TELEM_HEADER_IDX_OFFSET,
                     &telem, TELEM_RECORD_SIZE,
                     TELEM_MAX_RECORDS, &g_telemWriteIdx, fs_ready);

/* ---- data.csv (memes donnees que telem.bin, format texte a largeur fixe) ---- */
CSV_FormatFixedLine(csv_line, sizeof(csv_line), &telem);
RingFile_WriteRecord(CSV_LOG_FILE, CSV_DATA_OFFSET, 0,
                     csv_line, CSV_LINE_WIDTH,
                     CSV_MAX_RECORDS, &g_csvWriteIdx, fs_ready);
printf("[CSV %lu/%lu]  %s", (unsigned long)g_csvWriteIdx, (unsigned long)CSV_MAX_RECORDS, csv_line);

if (!gps_data.valid)
{
printf("GPS : en attente de fix... (fixQual=%u sats_utilises=%lu sats_visibles=%lu) (donnees capteurs enregistrees quand meme)\r\n",
      (unsigned)gps_data.fix_qual,
      (unsigned long)gps_data.num_sats_used,
      (unsigned long)gps_data.num_sats_view);
}
}
}

/* ============ 3. Etat carte SD ============ */
if (SDCardIsDetected())
{
HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, GPIO_PIN_SET);
}
else
{
HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, GPIO_PIN_RESET);
}
HAL_GPIO_TogglePin(LD2_GPIO_Port, LD2_Pin);
HAL_Delay(10);
}
}
/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
RCC_OscInitTypeDef RCC_OscInitStruct = {0};
RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};
RCC_PeriphCLKInitTypeDef PeriphClkInitStruct = {0};

/** Supply configuration update enable
*/
HAL_PWREx_ConfigSupply(PWR_LDO_SUPPLY);
/** Configure the main internal regulator output voltage
*/
__HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE0);

while(!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) {}
/** Macro to configure the PLL clock source
*/
__HAL_RCC_PLL_PLLSOURCE_CONFIG(RCC_PLLSOURCE_HSE);
/** Initializes the CPU, AHB and APB busses clocks
*/
RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
RCC_OscInitStruct.HSEState = RCC_HSE_BYPASS;
RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
RCC_OscInitStruct.PLL.PLLM = 1;
RCC_OscInitStruct.PLL.PLLN = 120;
RCC_OscInitStruct.PLL.PLLP = 2;
RCC_OscInitStruct.PLL.PLLQ = 20;
RCC_OscInitStruct.PLL.PLLR = 2;
RCC_OscInitStruct.PLL.PLLRGE = RCC_PLL1VCIRANGE_3;
RCC_OscInitStruct.PLL.PLLVCOSEL = RCC_PLL1VCOWIDE;
RCC_OscInitStruct.PLL.PLLFRACN = 0;
if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
{
Error_Handler();
}
/** Initializes the CPU, AHB and APB busses clocks
*/
RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
 |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2
 |RCC_CLOCKTYPE_D3PCLK1|RCC_CLOCKTYPE_D1PCLK1;
RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
RCC_ClkInitStruct.SYSCLKDivider = RCC_SYSCLK_DIV1;
RCC_ClkInitStruct.AHBCLKDivider = RCC_HCLK_DIV2;
RCC_ClkInitStruct.APB3CLKDivider = RCC_APB3_DIV2;
RCC_ClkInitStruct.APB1CLKDivider = RCC_APB1_DIV2;
RCC_ClkInitStruct.APB2CLKDivider = RCC_APB2_DIV2;
RCC_ClkInitStruct.APB4CLKDivider = RCC_APB4_DIV2;

if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_4) != HAL_OK)
{
Error_Handler();
}
PeriphClkInitStruct.PeriphClockSelection = RCC_PERIPHCLK_USART3|RCC_PERIPHCLK_SPI5
 |RCC_PERIPHCLK_USB|RCC_PERIPHCLK_I2C4|RCC_PERIPHCLK_USART16
 |RCC_PERIPHCLK_ADC;
PeriphClkInitStruct.PLL2.PLL2M = 1;
PeriphClkInitStruct.PLL2.PLL2N = 50;
PeriphClkInitStruct.PLL2.PLL2P = 2;
PeriphClkInitStruct.PLL2.PLL2Q = 4;
PeriphClkInitStruct.PLL2.PLL2R = 2;
PeriphClkInitStruct.PLL2.PLL2RGE = RCC_PLL2VCIRANGE_3;
PeriphClkInitStruct.PLL2.PLL2VCOSEL = RCC_PLL2VCOWIDE;
PeriphClkInitStruct.PLL2.PLL2FRACN = 0;
PeriphClkInitStruct.Spi45ClockSelection = RCC_SPI45CLKSOURCE_PLL2;
PeriphClkInitStruct.Usart234578ClockSelection = RCC_USART234578CLKSOURCE_D2PCLK1;
PeriphClkInitStruct.Usart16ClockSelection = RCC_USART16CLKSOURCE_D2PCLK2;
PeriphClkInitStruct.UsbClockSelection = RCC_USBCLKSOURCE_PLL;
PeriphClkInitStruct.I2c4ClockSelection = RCC_I2C4CLKSOURCE_D3PCLK1;
PeriphClkInitStruct.AdcClockSelection = RCC_ADCCLKSOURCE_CLKP;
if (HAL_RCCEx_PeriphCLKConfig(&PeriphClkInitStruct) != HAL_OK)
{
Error_Handler();
}
/** Enable USB Voltage detector
*/
HAL_PWREx_EnableUSBVoltageDetector();
}

/**
  * @brief SPI5 Initialization Function
  * @param None
  * @retval None
  */
static void MX_SPI5_Init(void)
{
hspi5.Instance = SPI5;
hspi5.Init.Mode = SPI_MODE_MASTER;
hspi5.Init.Direction = SPI_DIRECTION_2LINES;
hspi5.Init.DataSize = SPI_DATASIZE_8BIT;
hspi5.Init.CLKPolarity = SPI_POLARITY_LOW;
hspi5.Init.CLKPhase = SPI_PHASE_1EDGE;
hspi5.Init.NSS = SPI_NSS_SOFT;
hspi5.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_4;
hspi5.Init.FirstBit = SPI_FIRSTBIT_MSB;
hspi5.Init.TIMode = SPI_TIMODE_DISABLE;
hspi5.Init.CRCCalculation = SPI_CRCCALCULATION_DISABLE;
hspi5.Init.CRCPolynomial = 0x0;
hspi5.Init.NSSPMode = SPI_NSS_PULSE_DISABLE;
hspi5.Init.NSSPolarity = SPI_NSS_POLARITY_LOW;
hspi5.Init.FifoThreshold = SPI_FIFO_THRESHOLD_01DATA;
hspi5.Init.TxCRCInitializationPattern = SPI_CRC_INITIALIZATION_ALL_ZERO_PATTERN;
hspi5.Init.RxCRCInitializationPattern = SPI_CRC_INITIALIZATION_ALL_ZERO_PATTERN;
hspi5.Init.MasterSSIdleness = SPI_MASTER_SS_IDLENESS_00CYCLE;
hspi5.Init.MasterInterDataIdleness = SPI_MASTER_INTERDATA_IDLENESS_00CYCLE;
hspi5.Init.MasterReceiverAutoSusp = SPI_MASTER_RX_AUTOSUSP_DISABLE;
hspi5.Init.MasterKeepIOState = SPI_MASTER_KEEP_IO_STATE_ENABLE;
hspi5.Init.IOSwap = SPI_IO_SWAP_DISABLE;
if(HAL_SPI_Init(&hspi5) != HAL_OK)
{
Error_Handler();
}
}


/**
  * @brief USART3 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART3_UART_Init(void)
{
huart3.Instance = USART3;
huart3.Init.BaudRate = 115200;
huart3.Init.WordLength = UART_WORDLENGTH_8B;
huart3.Init.StopBits = UART_STOPBITS_1;
huart3.Init.Parity = UART_PARITY_NONE;
huart3.Init.Mode = UART_MODE_TX_RX;
huart3.Init.HwFlowCtl = UART_HWCONTROL_NONE;
huart3.Init.OverSampling = UART_OVERSAMPLING_16;
huart3.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
huart3.Init.ClockPrescaler = UART_PRESCALER_DIV1;
huart3.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
if (HAL_UART_Init(&huart3) != HAL_OK)
{
Error_Handler();
}
if (HAL_UARTEx_SetTxFifoThreshold(&huart3, UART_TXFIFO_THRESHOLD_1_8) != HAL_OK)
{
Error_Handler();
}
if (HAL_UARTEx_SetRxFifoThreshold(&huart3, UART_RXFIFO_THRESHOLD_1_8) != HAL_OK)
{
Error_Handler();
}
if (HAL_UARTEx_DisableFifoMode(&huart3) != HAL_OK)
{
Error_Handler();
}
}

/**
  * @brief USART6 Initialization Function (GPS NEO-6M)
  * @param None
  * @retval None
  */
static void MX_USART6_UART_Init(void)
{
huart6.Instance = USART6;
huart6.Init.BaudRate = 9600;
huart6.Init.WordLength = UART_WORDLENGTH_8B;
huart6.Init.StopBits = UART_STOPBITS_1;
huart6.Init.Parity = UART_PARITY_NONE;
huart6.Init.Mode = UART_MODE_TX_RX;
huart6.Init.HwFlowCtl = UART_HWCONTROL_NONE;
huart6.Init.OverSampling = UART_OVERSAMPLING_16;
huart6.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
huart6.Init.ClockPrescaler = UART_PRESCALER_DIV1;
huart6.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
if (HAL_UART_Init(&huart6) != HAL_OK)
{
Error_Handler();
}
if (HAL_UARTEx_SetTxFifoThreshold(&huart6, UART_TXFIFO_THRESHOLD_1_8) != HAL_OK)
{
Error_Handler();
}
if (HAL_UARTEx_SetRxFifoThreshold(&huart6, UART_RXFIFO_THRESHOLD_1_8) != HAL_OK)
{
Error_Handler();
}
if (HAL_UARTEx_DisableFifoMode(&huart6) != HAL_OK)
{
Error_Handler();
}
}

/**
  * @brief I2C4 Initialization Function (AHT30)
  * @param None
  * @retval None
  */
static void MX_I2C4_Init(void)
{
hi2c4.Instance = I2C4;
hi2c4.Init.Timing = 0x307075B1;
hi2c4.Init.OwnAddress1 = 0;
hi2c4.Init.AddressingMode = I2C_ADDRESSINGMODE_7BIT;
hi2c4.Init.DualAddressMode = I2C_DUALADDRESS_DISABLE;
hi2c4.Init.OwnAddress2 = 0;
hi2c4.Init.OwnAddress2Masks = I2C_OA2_NOMASK;
hi2c4.Init.GeneralCallMode = I2C_GENERALCALL_DISABLE;
hi2c4.Init.NoStretchMode = I2C_NOSTRETCH_DISABLE;
if (HAL_I2C_Init(&hi2c4) != HAL_OK)
{
Error_Handler();
}
if (HAL_I2CEx_ConfigAnalogFilter(&hi2c4, I2C_ANALOGFILTER_ENABLE) != HAL_OK)
{
Error_Handler();
}
if (HAL_I2CEx_ConfigDigitalFilter(&hi2c4, 0) != HAL_OK)
{
Error_Handler();
}
}

/**
  * @brief ADC3 Initialization Function (capteur temperature interne STM32)
  * @param None
  * @retval None
  */
static void MX_ADC3_Init(void)
{
ADC_ChannelConfTypeDef sConfig = {0};

__HAL_RCC_ADC3_CLK_ENABLE();

hadc3.Instance = ADC3;
hadc3.Init.ClockPrescaler = ADC_CLOCK_ASYNC_DIV4;
hadc3.Init.Resolution = ADC_RESOLUTION_16B;
hadc3.Init.ScanConvMode = ADC_SCAN_DISABLE;
hadc3.Init.EOCSelection = ADC_EOC_SINGLE_CONV;
hadc3.Init.LowPowerAutoWait = DISABLE;
hadc3.Init.ContinuousConvMode = DISABLE;
hadc3.Init.NbrOfConversion = 1;
hadc3.Init.DiscontinuousConvMode = DISABLE;
hadc3.Init.ExternalTrigConv = ADC_SOFTWARE_START;
hadc3.Init.ExternalTrigConvEdge = ADC_EXTERNALTRIGCONVEDGE_NONE;
hadc3.Init.ConversionDataManagement = ADC_CONVERSIONDATA_DR;
hadc3.Init.Overrun = ADC_OVR_DATA_OVERWRITTEN;
hadc3.Init.LeftBitShift = ADC_LEFTBITSHIFT_NONE;
hadc3.Init.OversamplingMode = DISABLE;

if (HAL_ADC_Init(&hadc3) != HAL_OK)
{
Error_Handler();
}

/* Canal interne du capteur de temperature, echantillonnage long (capteur lent) */
sConfig.Channel = ADC_CHANNEL_TEMPSENSOR;
sConfig.Rank = ADC_REGULAR_RANK_1;
sConfig.SamplingTime = ADC_SAMPLETIME_810CYCLES_5;
sConfig.SingleDiff = ADC_SINGLE_ENDED;
sConfig.OffsetNumber = ADC_OFFSET_NONE;
sConfig.Offset = 0;

if (HAL_ADC_ConfigChannel(&hadc3, &sConfig) != HAL_OK)
{
Error_Handler();
}
}

/**
  * @brief USB_OTG_FS Initialization Function
  * @param None
  * @retval None
  */
static void MX_USB_OTG_FS_PCD_Init(void)
{
hpcd_USB_OTG_FS.Instance = USB_OTG_FS;
hpcd_USB_OTG_FS.Init.dev_endpoints = 9;
hpcd_USB_OTG_FS.Init.speed = PCD_SPEED_FULL;
hpcd_USB_OTG_FS.Init.dma_enable = DISABLE;
hpcd_USB_OTG_FS.Init.phy_itface = PCD_PHY_EMBEDDED;
hpcd_USB_OTG_FS.Init.Sof_enable = ENABLE;
hpcd_USB_OTG_FS.Init.low_power_enable = DISABLE;
hpcd_USB_OTG_FS.Init.lpm_enable = DISABLE;
hpcd_USB_OTG_FS.Init.battery_charging_enable = ENABLE;
hpcd_USB_OTG_FS.Init.vbus_sensing_enable = ENABLE;
hpcd_USB_OTG_FS.Init.use_dedicated_ep1 = DISABLE;
if (HAL_PCD_Init(&hpcd_USB_OTG_FS) != HAL_OK)
{
Error_Handler();
}
}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
GPIO_InitTypeDef GPIO_InitStruct = {0};

/* GPIO Ports Clock Enable */
__HAL_RCC_GPIOC_CLK_ENABLE();
__HAL_RCC_GPIOF_CLK_ENABLE();
__HAL_RCC_GPIOH_CLK_ENABLE();
__HAL_RCC_GPIOB_CLK_ENABLE();
__HAL_RCC_GPIOD_CLK_ENABLE();
__HAL_RCC_GPIOG_CLK_ENABLE();
__HAL_RCC_GPIOA_CLK_ENABLE();

/*Configure GPIO pin Output Level */
HAL_GPIO_WritePin(SD_SELECT_GPIO_Port, SD_SELECT_Pin, GPIO_PIN_SET);

/*Configure GPIO pin Output Level */
HAL_GPIO_WritePin(GPIOB, LD3_Pin|LD2_Pin, GPIO_PIN_RESET);

/*Configure GPIO pin Output Level */
HAL_GPIO_WritePin(USB_PowerSwitchOn_GPIO_Port, USB_PowerSwitchOn_Pin, GPIO_PIN_RESET);

/*Configure GPIO pin : USER_Btn_Pin */
GPIO_InitStruct.Pin = USER_Btn_Pin;
GPIO_InitStruct.Mode = GPIO_MODE_IT_RISING;
GPIO_InitStruct.Pull = GPIO_NOPULL;
HAL_GPIO_Init(USER_Btn_GPIO_Port, &GPIO_InitStruct);

/*Configure GPIO pin : SD_DETECT_Pin */
GPIO_InitStruct.Pin = SD_DETECT_Pin;
GPIO_InitStruct.Mode = GPIO_MODE_IT_FALLING;
GPIO_InitStruct.Pull = GPIO_PULLUP;
HAL_GPIO_Init(SD_DETECT_GPIO_Port, &GPIO_InitStruct);

/*Configure GPIO pin : SD_SELECT_Pin */
GPIO_InitStruct.Pin = SD_SELECT_Pin;
GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
GPIO_InitStruct.Pull = GPIO_PULLUP;
GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_HIGH;
HAL_GPIO_Init(SD_SELECT_GPIO_Port, &GPIO_InitStruct);

/*Configure GPIO pins : LD3_Pin LD2_Pin */
GPIO_InitStruct.Pin = LD3_Pin|LD2_Pin;
GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
GPIO_InitStruct.Pull = GPIO_NOPULL;
GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

/*Configure GPIO pin : USB_PowerSwitchOn_Pin */
GPIO_InitStruct.Pin = USB_PowerSwitchOn_Pin;
GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
GPIO_InitStruct.Pull = GPIO_NOPULL;
GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
HAL_GPIO_Init(USB_PowerSwitchOn_GPIO_Port, &GPIO_InitStruct);

/*Configure GPIO pin : USB_OverCurrent_Pin */
GPIO_InitStruct.Pin = USB_OverCurrent_Pin;
GPIO_InitStruct.Mode = GPIO_MODE_INPUT;
GPIO_InitStruct.Pull = GPIO_NOPULL;
HAL_GPIO_Init(USB_OverCurrent_GPIO_Port, &GPIO_InitStruct);

}

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
while(1);
}

void DEBUG_Message(const char* msg, const char* function, const char* file, int line)
{
printf("Debug: %s, Function %s, File: %s, Line %i\n", msg, function ,file, line);
}

#ifdef  USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
printf("Wrong parameters value: file %s on line %lu\r\n", file, (unsigned long)line);
}
#endif /* USE_FULL_ASSERT */

/************************ (C) COPYRIGHT STMicroelectronics *****END OF FILE****/
