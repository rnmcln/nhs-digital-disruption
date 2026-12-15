#!/usr/bin/env bash
# Full pipeline. With --harvest the panels are rebuilt from the NHS England source
# files (cached by URL hash under cache/); otherwise the supplied panels are used.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out figures

if [[ "${1:-}" == "--harvest" ]]; then
  mkdir -p cache
  echo "== harvest panels"
  for fy in 2022-23 2023-24 2024-25 2025-26; do python3 -W ignore harvest.py rtt "$fy"; done
  for fy in 2021-22 2022-23 2023-24 2024-25 2025-26; do python3 -W ignore harvest.py dm01 "$fy"; done
  python3 -W ignore harvest.py dm01_bytest RBL
  python3 -W ignore harvest.py extended
  python3 -W ignore cwt_build.py
  python3 -W ignore manifest.py
  python3 -W ignore ods_map.py
fi

echo "== result tables"
python3 -W ignore -c "from results import wirral, eventstudy_tables, randinf_tables; wirral(); eventstudy_tables(); randinf_tables()"
python3 -W ignore -c "from results2 import break_table, residuals, modality_table, pretrend_and_scale, leaveout_and_placebos, robustness_A1, wirral_fds, static_count_model; break_table(); residuals(); modality_table(); pretrend_and_scale(); leaveout_and_placebos(); robustness_A1(); wirral_fds(); static_count_model()"
python3 -W ignore extensions.py
python3 -W ignore dependency.py
python3 -W ignore supplier.py
python3 -W ignore wirral.py
python3 -W ignore derived.py
python3 -W ignore checks.py

echo "== figures"
python3 -W ignore make_figures.py
echo "== done"
