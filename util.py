import glob, re, pandas as pd, numpy as np
MON = {m.upper(): i+1 for i, m in enumerate(
    ['January','February','March','April','May','June','July','August','September','October','November','December'])}

def load_rtt(pattern='out/rtt_panel_*.csv'):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))], ignore_index=True)
    def d(p):
        m = re.match(r'RTT-([A-Za-z]+)-(\d{4})', str(p))
        return pd.Timestamp(int(m.group(2)), MON[m.group(1).upper()], 1) if m else pd.NaT
    df['date'] = df['Period'].map(d)
    return df.dropna(subset=['date']).drop_duplicates(['date','Provider Org Code','specialty'])

TREATED = {'RJ1': "Guy's and St Thomas'", 'RJZ': "King's College Hospital",
           'RJ2': "Lewisham and Greenwich", 'RV5': "South London and Maudsley"}
WIRRAL = {'RBL': "Wirral University Teaching Hospital"}

def load_dm01(pattern='out/dm01_panel_*.csv'):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))], ignore_index=True)
    def d(p):
        m = re.match(r'DM01-([A-Za-z]+)-(\d{4})', str(p))
        return pd.Timestamp(int(m.group(2)), MON[m.group(1).upper()], 1) if m else pd.NaT
    df['date'] = df['Period'].map(d)
    return (df.dropna(subset=['date'])
              .sort_values('date')
              .drop_duplicates(['date', 'Provider Org Code'], keep='last'))
