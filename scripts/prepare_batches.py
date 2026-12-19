import time
from pathlib import Path
import pandas as pd

RAW_FILE = Path("data/raw/ref-des-medicaments-cnops-2014.xlsx")
SHEET_NAME = "Réf. des médicaments"
STREAM_DIR = Path("data/stream_input")
BATCH_SIZE = 500        # ~12 micro-lots pour 5 917 lignes
DELAY_SECONDS = 3       # Pause entre chaque lot (0 pour tout générer d'un coup)


def main():
    STREAM_DIR.mkdir(parents=True, exist_ok=True)

    # Nettoyer d'anciens lots éventuels
    for old_file in STREAM_DIR.glob("batch_*.csv"):
        old_file.unlink()

    print(f"Lecture de {RAW_FILE}...")
    df = pd.read_excel(RAW_FILE, sheet_name=SHEET_NAME)

    # Mélanger les lignes pour simuler un flux varié (princeps/génériques mélangés)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    total_rows = len(df)
    num_batches = (total_rows + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"{total_rows} lignes -> {num_batches} micro-lots de {BATCH_SIZE} max.\n")

    for i in range(num_batches):
        start = i * BATCH_SIZE
        end = min(start + BATCH_SIZE, total_rows)
        batch_df = df.iloc[start:end]

        batch_path = STREAM_DIR / f"batch_{i + 1:02d}.csv"
        batch_df.to_csv(batch_path, index=False, encoding="utf-8")
        print(f"[LOT {i + 1:02d}/{num_batches}] Écrit : {batch_path} ({len(batch_df)} lignes)")

        if DELAY_SECONDS > 0 and i < num_batches - 1:
            time.sleep(DELAY_SECONDS)

    print("\nSimulation de flux terminée.")


if __name__ == "__main__":
    main()