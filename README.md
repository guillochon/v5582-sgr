# STEREO observations of the nova V5582 Sgr two weeks before its discovery

Manuscript, search code and results. The Heliospheric Imager HI-1 of STEREO-B recorded V5582 Sgr (Nova Sgr 2009 No. 2) from 2009 February 7 to 26, starting 13 days before the earliest observation reported so far. The nova was already fading, then brightened again by 1.25 mag within five days, and was discovered at the top of this rebrightening.

The nova turned up in a search of the HI-1 images of both STEREO spacecraft for novae and other new stars that had escaped notice near the Sun. That search found no unknown nova.

| Path | Contents |
|---|---|
| `paper/` | The manuscript, the compiled PDFs (`preprint.pdf`, `submit.pdf`), the figures and their scripts |
| `research/data/` | The measurements behind the paper: STEREO-B and STEREO-A daily values, the rebrightening and its controls, image cutouts, ground-based magnitudes, OGLE photometry |
| `research/paper_numbers.py` | Prints the numbers in the paper from those tables |
| `research/rebrightening.py` | February 19 to 26 from the full images, with injected stars and steady stars as controls |
| `research/table.py` | Writes the table of the paper |
| `research/cutouts.py`, `research/colorterm.py` | Cutouts with control measurements; color term of the magnitude scale |
| `novae/` | The search: daily sky maps, comparison of orbits, injected stars, vetting, limits, light curves |
| `results/` | Candidates, controls (inverted search), recovery of injected stars, limits, light curves |
| `tests/` | Unit tests of the search code |

**Magnitude scale.** Columns named `V` in the light-curve tables of `results/` and `research/data/` hold HI magnitudes (m_HI in the paper). They equal V only for stars of BP - RP = 0.94; redder sources are brighter in m_HI than in V.

**Running it.** The figure scripts and `research/paper_numbers.py` run from the tables stored here (numpy, scipy, pandas, matplotlib). The search itself, `cutouts.py`, `colorterm.py` and `rebrightening.py` do not run from this repository alone: they are working code that expects a sibling folder `stereo-vulcanoids` with processed HI-1 images and plate solutions, which is not included. The images are public in the STEREO archive.

Build the paper with `cd paper && latexmk -pdf`. This is a snapshot of a working repository.

## License

MIT, see [LICENSE](LICENSE). Survey data keep the terms of their own sources: the OGLE photometry is from the OGLE atlas of classical novae (Mroz et al. 2015, ApJS, 219, 26), and the ground-based magnitudes are from CBET 1816 and the ASAS-3 archive.
