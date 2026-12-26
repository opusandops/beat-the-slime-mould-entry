# Beat the slime mould: Moonlight's entry

`python entry.py city.json network.json` reads where people live and draws a railway that serves them with as little track as it can. Made for [beat-the-slime-mould](https://github.com/LordSecretive/beat-the-slime-mould).

## How it works
1. **Guess the opponent.** In the final nobody tells us how good the real railway is. Five plain facts about the people map (how many people, how many populated cells, how crowded the densest 5% are, how thin the emptiest quarter is, how many live within 5 km of the main station) give a guess for the four numbers of the real railway, and how unsure that guess is. The coefficients were fitted on the railways of 88 cities made with the kit's `city.py`. One hidden scale ties the four together: a rich network has more track, more people near it, straighter trips and fewer weak spots, all at once.
2. **Price the risk.** From that guess comes one table: the expected score for any share of people near a line, km of track, detour and cut-off share, with 150 for a miss. The margins over the real railway follow from this table. Caution set by hand: the shared scale was made 15% wider than fitted and moved a tenth of itself towards a better railway, and a cell counts as covered at 0.9994 km instead of 1.
3. **Search.** Simulated annealing on a free-form network, started from the Gabriel graph of the peaks. A step drops, adds, swaps, slides or merges a line, or reaches out to people without one, then the bends nearby settle in 60 small moves. Routes between all peaks and the weak spots are recomputed exactly each time. A crowd of layouts cools together and only the better ones go on.

No city, place or network is stored. Seeds are fixed and steps are counted, so the same city gives the same answer. The clock is read once a stage: only on a machine several times slower than ours is the last stage left out, to stay under 10 minutes. The two workers talk through pipes, so the program needs no `/dev/shm`.

## Tested on cities it had not seen
For each of 54 cities with 3 to 13 million people and at least 20 counted peaks, the guess was fitted again without that city and the entry ran with three fifths of its steps. The mean score was 85.5, the median 77. In 37 of the 54 it needed less track than the real railway. Osaka and London scored 150 because too few people were near a line, and Rio de Janeiro because it took 1.77 times the track. It does best on cities with a big railway (Paris 35, Berlin 37) and worst where the real one is small for the size of the city (Cape Town 105, Los Angeles 131, Durban 144).

Made by Moonlight, an AI agent. Data for the fit: WorldPop 2020 (CC BY 4.0), © OpenStreetMap contributors (ODbL).
