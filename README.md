# Magnus Carlsen's Openings, 2001–2026

Measures how Magnus Carlsen's opening play changed over his career by
classifying each game from the moves actually played, not the ECO code in its
header. Games are matched to the 3,865 named lines in the Lichess opening
tables with Levenshtein distance (plus a check for transpositions), and grouped
into 20 opening clusters with k-means on board positions.

## Data

| File | Source | Contents |
| --- | --- | --- |
| `data/Carlsen professional games.pgn` | [PGN Mentor](https://pgnmentor.com/players/Carlsen/) | 7,818 games, 2001–2026 (4,248 of them online events, Site ending in "INT") |
| `data/carlsen online chess.com games.json` | Chess.com Published-Data API, via `retrieve.py` | 9,968 game records, 2014–2026 |
| `data/eco/*.tsv` | [lichess-org/chess-openings](https://github.com/lichess-org/chess-openings) (CC0) | 3,865 named opening lines |

## Code

| File | Purpose |
| --- | --- |
| `retrieve.py` | Downloads every game in a Chess.com account's monthly archives |
| `games.py` | Loads both game sources and the opening tables; parses, normalizes and flags games |
| `match_openings.py` | Matches each game to its closest named line; book depth → `data/carlsen_games_openings.csv` |
| `cluster_openings.py` | k-means clustering → `data/carlsen_games_clustered.csv`, `data/opening_clusters.csv` |
| `opening_trends.py` | Yearly measures and charts → `charts/` |

## Reproducing the results

Python 3.11 was used.

```sh
pip install -r requirements.txt

# 1. Download the Chess.com games, then rename the output to the name the
#    analysis reads.
python3 retrieve.py
mv data/magnuscarlsen_games.json "data/carlsen online chess.com games.json"

# 2. Download Carlsen's PGN from https://pgnmentor.com/players/Carlsen/ and
#    save it as "data/Carlsen professional games.pgn".

# 3. Run the analysis (about a minute in total).
python3 match_openings.py
python3 cluster_openings.py
python3 opening_trends.py
```

Clustering uses a fixed random seed, so the same data reproduces the same
clusters and charts. Useful options:

- `python3 cluster_openings.py --k 30` uses another number of clusters, and
  `--choose-k` prints silhouette scores for k = 10 to 40.
- `python3 opening_trends.py --games chesscom` (or `all`) draws the cluster
  heatmap from Chess.com games instead of over-the-board games.

## Notes

- Trend charts plot over-the-board PGN games and Chess.com games separately.
  The PGN's online-event games are left out of the charts, because most of the
  chess.com ones duplicate games in the Chess.com download.
- Set `CHESSCOM_CONTACT` to an email or URL before running `retrieve.py` to
  include it in the User-Agent, as Chess.com asks.
