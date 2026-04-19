.PHONY: help analyze-final discharge-plot perfetto-cpu perfetto-nnapi

help:
	@echo "Common validation commands:"
	@echo "  make perfetto-cpu     Run CPU repeatability with current config"
	@echo "  make perfetto-nnapi   Run NNAPI repeatability with current config"
	@echo "  make analyze-final    Rebuild final Perfetto repeatability tables/plots"
	@echo "  make discharge-plot   Rebuild in-trace discharge comparison plot"

perfetto-cpu:
	python3 perfetto_validation.py repeatability \
	  --provider cpu \
	  --reps 10 \
	  --silence-s 0 \
	  --output-dir perfetto_results_cpu_final_w06_s00_m48_c00

perfetto-nnapi:
	python3 perfetto_validation.py repeatability \
	  --provider nnapi \
	  --reps 10 \
	  --silence-s 3 \
	  --output-dir perfetto_results_nnapi_final_w06_s03_m48_c00

analyze-final:
	python3 analyze_validation.py \
	  --only repeat \
	  --perfetto-dir perfetto_results_cpu_final_w06_s00_m48_c00 \
	  --perfetto-dir perfetto_results_nnapi_final_w06_s03_m48_c00 \
	  --plots-dir plots/final_perfetto_profiles_mj \
	  --tables-dir tables/final_perfetto_profiles_mj

discharge-plot:
	python3 plot_discharge_timeseries.py \
	  --summary-run-root perfetto_discharge_runs \
	  --perfetto-in-trace-only
