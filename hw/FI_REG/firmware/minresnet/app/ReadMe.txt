MODIFICATIONS OF INITIAL TEMPLATE
	-	Commented IRQ_HANDLER(IRQ_TIM2_HANDLER) in Modules/Drivers/Timers/TIM/src/sr5e1/tim_dev.c:612
	
	-	Modified files
		-	SR5E1_AI_Demo_7000P/lib/validation/src/aiValidation_ST_AI.c
		- 	Makefile
		- 	main.c
		-	app folder

FAULT INJECTION FLOW

set in app_stellar-studio-ai.h
#define DEF_DATA_IN \
		__attribute__((section(".dtcm"))) STAI_ALIGNED(32) static uint8_t data_in_1[STAI_MNETWORK_IN_1_SIZE_BYTES]; \
  stai_ptr data_ins[] = { \
    data_in_1, \
  }; \
