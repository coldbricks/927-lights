# How true is it?

A show about something real has to be right. This page lists what the shows claim, where each claim comes from, and how sure it is. **A wrong number is a bug: [tell us](https://github.com/coldbricks/927-lights/issues/new/choose).**

| Word | Means |
|---|---|
| **maker** | in the maker's own manual or data sheet |
| **rule** | a law, a standard, or the agency in charge |
| **science** | a paper or a textbook |
| **reference** | an encyclopedia, the press, a trade site |
| **hobby** | hobbyists observed it, and no official document was found |
| **computed** | follows from physics or mathematics, and the code works it out |
| **measured** | measured on the hardware itself |
| **open** | assumed or guessed, because nobody knows yet |

The top of every file in `lights/shows/` has the same facts in more detail.

## The laptop and the simulator

| What | Where it comes from | How sure |
|---|---|---|
| 927 lights: 104 keys, 12 around the bottom edge, 1 logo, 810 white LEDs on the lid | the devices report the first 117 and where each one sits; the lid takes 810 values | measured |
| At most 48 of the 117 lamps change per trip over USB, 104 trips a second. All 117 at once would be 50 a second. The lid takes 60 pictures a second | timed on a G835LX | measured |
| The browser shows the bytes the laptop gets, at that pace. The code that decides which lamps go first is the same file (`lights/pace.py`) | | |
| Where the lid's LEDs are: 15 rows, 68 columns, falling 34.7 degrees from left to right as seen from behind | ASUS's own numbers for this lid | maker |
| Lid, logo, trackpad and hinges | measured in Notebookcheck's photos, with the keys as the ruler. They fit within half a millimeter | measured, in photos |
| A lamp gives twice the light for twice the number, and its red, green and blue are plain red, green and blue | assumed. Nobody has put a light meter on it | **open** |

## Towers and radio

| What | Where it comes from | How sure |
|---|---|---|
| BALD MOUNTAIN: the mast is 224.9 m (738 ft) with everything on it, the county's tower 94.5 m (310 ft). The county's is white until dark, then red | FCC antenna registrations 1004249 and 1226399. Ridge, sky and towers are drawn from a photo of 2006 | rule |
| Red beacons flash 30 times a minute, give or take 3. A tower up to 200 feet usually needs no light, which is why so many cell towers are 199 | FAA AC 70/7460-1M and [AC 150/5345-43J](https://www.faa.gov/documentLibrary/media/Advisory_Circular/150-5345-43J.pdf) | rule |
| TOWER LIGHTS: twelve towers make 55, 56 ... 66 flashes in two minutes, so they meet again after exactly two minutes | | computed |
| GRAVEYARD CAB: flashing green is "come back and land", steady green "cleared to land", and at night the pilot answers by blinking his lights. The airport beacon makes 24 to 30 flashes a minute | FAA AIM 4-3-13 and [2-1-9](https://www.angleofattack.com/aim/chapter-2/2-1-9/) | rule |
| AM RADIO: twelve stations with their real frequencies and transmitter sites. The miles are counted from the airport you picked. By day only a station within 200 miles is heard, at night the far ones come in and fade | all twelve sites compared with their Wikipedia pages: WSM, WLW, WSB, WBBM, WGY, KOA, WWL, KDKA, WHO, KMOX, KSL, WOAI. The 200 miles are a round number | reference |
| FM RADIO: the lid is the signal of a station, one kilohertz a column: L+R up to 15, pilot at 19, L-R 23 to 53, text at 57, a side program at 67 | ITU-R BS.450; [Wikipedia](https://en.wikipedia.org/wiki/FM_broadcasting) | rule |
| MODULATION: sidebands are Bessel functions, and at an index of 2.405 nothing is left on the carrier | | computed |
| HARMONY: 4:5:6:7 stands still, and its overtones add up to a note that nobody sings | barbershop singers do it: [the chord](https://en.wikipedia.org/wiki/Harmonic_seventh_chord), [the note](https://en.wikipedia.org/wiki/Barbershop_music) | science |

## Heart, brain, nerves

| What | Where it comes from | How sure |
|---|---|---|
| QRST: 50 ms to the node in the middle, a tenth of a second of waiting there, then down a fast line, and all of the big muscle within 80 ms | [OpenStax, Anatomy and Physiology, 19.2](https://openstax.org/books/anatomy-and-physiology-2e/pages/19-2-cardiac-muscle-and-electrical-activity): 50, 100, 25 and 75 ms | science |
| A false alarm because somebody brushes his teeth | [American Family Physician, September 15, 2006](https://www.aafp.org/afp/2006/0915/p921.html): it happened, and the normal beats were still visible inside | science |
| BRAIN WAVES: spindles 13 a second, slow waves 0.8 a second, running from front to back at 1.2 to 7 m/s | [Massimini and others, J. Neurosci. 24 (2004)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6729597) | science |
| 22 wires. They go on your head, face, chest and legs | the usual minimum for a [sleep study](https://en.wikipedia.org/wiki/Polysomnography) | reference |
| EMG: 3 ms to the thumb, and 26 the long way, up to the spine and back. Small units join first, big ones last | [healthy people](https://pmc.ncbi.nlm.nih.gov/articles/PMC8015621/): 3.0 ± 0.4 and 24.5 ± 2.1 ms, up to 31 if you are tall; [Henneman's size principle](https://en.wikipedia.org/wiki/Henneman%27s_size_principle) | science |
| STUBBED TOE: touch 55 m/s, sharp pain 15, dull pain 1.2. The way from toe to head is 2.1 m of keys, in real time | Neuroscience, 2nd ed. ([NCBI](https://www.ncbi.nlm.nih.gov/books/NBK10965/)). In the spine the slow one makes 1 to 4 m/s (Kakigi and others, 2003) | science |
| EIGHT DIFFICULT: when one gets in, the egg lets go of billions of zinc atoms, in waves. You can only see that in a lab, with a dye | Northwestern University, [2014](https://news.northwestern.edu/stories/2014/12/stunning-zinc-fireworks-when-egg-meets-sperm) (mice) and [2016](https://news.northwestern.edu/stories/2016/04/radiant-zinc-fireworks-reveal-quality-of-human-egg) (human eggs) | science |

## From Finally

| What | Where it comes from | How sure |
|---|---|---|
| UVB-76: 4625 kHz, on the air since the 1970s, about 25 buzzes a minute. Before 1990 it was a short pip every two seconds. Its name since the end of 2020 is NZhTI | [priyom.org](https://priyom.org/military-stations/russia/the-buzzer); [Wikipedia](https://en.wikipedia.org/wiki/UVB-76) | hobby |
| RED SPRITE: 50 to 90 km up, 5 to 30 km wide, gone in hundredths of a second. The first picture, in July 1989, was an accident | [NASA, Sprites94](https://ntrs.nasa.gov/search.jsp?R=19950056924); [Wikipedia](https://en.wikipedia.org/wiki/Sprite_(lightning)) | science |
| GREEN FLASH: one second of green. Usually it is no more than two | [Wikipedia](https://en.wikipedia.org/wiki/Green_flash) | reference |
| Y2K: at least 300 billion dollars | [the low end of the estimates](https://en.wikipedia.org/wiki/Year_2000_problem) | reference |
| BLACKOUT '77: lightning took the lines one after another, and 25 hours later all of the power was back. The turntables are a story people tell | [Wikipedia](https://en.wikipedia.org/wiki/New_York_City_blackout_of_1977); PBS American Experience, "Blackout" | reference |

## One ordinary day

| What | Where it comes from | How sure |
|---|---|---|
| MATH TEST: look up at a clock and its first second takes too long | [Yarrow and others, Nature 414 (2001)](https://openaccess.city.ac.uk/id/eprint/333/) | science |
| FIRE ALARM: strobes flash once or twice a second, all at once. The horn: half a second on, half off, three times, then a second and a half of nothing | NFPA 72; [Wikipedia](https://en.wikipedia.org/wiki/Fire_alarm_notification_appliance) | rule |
| PHANTOM JAM: each driver only watches the one ahead, and one tap on the brakes makes a jam that rolls backward | the Intelligent Driver Model of Treiber, Hennecke and Helbing. In 2008, [22 real cars in Japan](https://www.eurekalert.org/news-releases/677375) did it on [a ring of 230 meters](https://math.mit.edu/traffic/) | science |
| DIAL-UP: 2,100 Hz that flips over every 450 ms, 300-baud chatter, test tones with four gaps, then all of it | the order: [Oona Raisanen, "The sound of the dialup, pictured"](https://www.windytan.com/2012/11/the-sound-of-dialup-pictured.html). [The first tone](https://en.wikipedia.org/wiki/Answer_tone). The four gaps: ITU-T V.34, line probing without 900, 1200, 1800 and 2400 Hz | reference |
| POPCORN: the plate turns once in ten seconds | [US patent 4,939,333](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4939333): ten seconds on 60 Hz power, twelve on 50 | reference |
| LAUNDROMAT: in a drum half a meter wide, clothes stick to the wall above 60 turns a minute | | computed |
| MOTEL POOL: bright lines are where the waves bend the rays together | | computed |

## Before the crowd, and the arena

| What | Where it comes from | How sure |
|---|---|---|
| LOAD-IN: a one-ton chain hoist lifts 16 feet a minute | [CM Lodestar, one ton](https://www.mcmaster.com/product/3316T971/) | reference |
| HOUSE LIGHTS: metal halide takes minutes to warm up, blue first, and will not light again while it is hot | [Wikipedia](https://en.wikipedia.org/wiki/Metal-halide_lamp): up to five minutes, and at first only the bluish mercury glows | reference |
| FOCUS CALL: cool from one side, warm from the other | [Stanley McCandless](https://en.wikipedia.org/wiki/Stanley_McCandless), 1932 | reference |
| POWER ALLEY: two stacks nine meters apart, five fingers of bass at 100 Hz | | computed |
| SOUNDCHECK: 90 m to the back wall, 0.26 s there and 0.52 s there and back | 343 m/s | computed |
| BEAMS: 540 degrees of pan in 2.45 s, a beam of at most 3.8 degrees | [Clay Paky Sharpy](https://www.claypaky.it/products/sharpy-legacy/) | maker |
| ATOMIC STROBES: up to 30 flashes a second (25 on European power). Its own programs: ramp up, ramp down, up and down, random, lightning, spikes, and the blinder | [Martin Atomic 3000 manual](https://cdn01.4wall.com/cms/rentals/files/f5612f428c904f.pdf) | maker |
| PAR CANS: aircraft landing lights run on 28 volts, so four go in series, and when one dies all four go dark | [ControlBooth](https://www.controlbooth.com/wiki/?title=ACL); a [dealer's page](https://www.musson.com/par-64-acl-lamp-4552-250w-28v.html) says they must be | reference |
| 50,000 WRISTBANDS: driven by infrared, half of them on one and three, half on two and four | [Philadelphia Inquirer, June 2015](https://www.inquirer.com/philly/business/20150616_Gizmo_Guy__Chip_makes_Swift_s_fans_even_more_of_the_event.html) | reference |

## Aircraft and airports

All strobes run in real seconds, whatever the speed slider says.

| What | Where it comes from | How sure |
|---|---|---|
| Red left, green right, white at the back. 40 to 100 flashes a minute | 14 CFR 25.1385 and [25.1401](https://www.law.cornell.edu/cfr/text/14/25.1401) | rule |
| A320: wing strobes 50 ms on, 60 off, 50 on; tail 110 ms at the same moment; both beacons half a second later; 60 a minute | Goodrich / Collins, "LED Anti-Collision Lighting System for Airbus A320 Family" | maker |
| 737: one xenon flash, 42 a minute, three strobes together | 737NG training notes, ATA 33. That white and red run on separate clocks is what spotters report | maker, **hobby** for the clocks |
| 747: all white together every 1.143 s, both red 0.43 s later | an enthusiast's diagram of the 747-400, read frame by frame. No Boeing document was found, and none at all for the 747-100, which borrows it in TWA HEAVY | **hobby** |
| G450: three strobes on one clock, 47 a minute; landing lights that pulse left and right, 45 a minute | Gulfstream maintenance manual 33-42-00; FAA equipment list; Pulselite. The rate of its red beacon is a guess | maker, **open** for the beacon |
| Skyhawk: four pulses in 0.4 s, 45 bursts a minute, 20 joules and then three times 8 | Whelen installation manual; AOPA Pilot, April 1995 | maker |
| TWA HEAVY: N93119 was a 747-131, built in 1971. Runway 22R, airborne about 8:19 p.m. The tower called it "TWA 800 heavy" | NTSB AAR-00/03; [Wikipedia](https://en.wikipedia.org/wiki/TWA_Flight_800) | rule |
| CAT III: approach lights out to 2,400 feet, crossbars at 1,000 and 500, red side rows inside 1,000. The rabbit runs twice a second and ends at the 1,000-foot bar. Two white and two red PAPI lights: on the glide path | the American ALSF-2; [AVweb](https://avweb.com/features/approach-light-secrets/); FAA AIM 2-1 | rule |
| APPROACH CONTROL: one turn every 4.8 seconds | [ASR-9](https://en.wikipedia.org/wiki/ASR-9) and ASR-11: 12.5 turns a minute | reference |
| AIRLINES: call signs the way controllers say them | FAA JO 7340.2. The colors are ours, close to the real ones | rule |

## Night, sky and films

| What | Where it comes from | How sure |
|---|---|---|
| MOONLIGHT: tonight's phase, right to within ten minutes | mean orbits plus 15 corrections, after Meeus. Tested against eight published new and full moons | computed |
| FIREFLIES: a stroke of light, then about six seconds of dark | Photinus pyralis: 0.6 to 0.8 s, every five to seven seconds ([USA-NPN](https://mynpn.usanpn.org/npnapps/species/Photinus/pyralis), [Wikipedia](https://en.wikipedia.org/wiki/Photinus_pyralis)). Ours glow a full second | science |
| RIG FOR RED: the eye's night cells hardly see red | [rods](https://en.wikipedia.org/wiki/Rod_cell) see best at 498 nm and next to nothing beyond 640 | science |
| CHERENKOV: blue light from electrons that are faster than light is *in water*, which is three quarters of its speed in empty space | [Wikipedia](https://en.wikipedia.org/wiki/Cherenkov_radiation) | science |
| AURORA, LIVE SKY, PLANET EARTH, NEW BLOCK, REAL TRAFFIC: live data from NOAA, aviationweather.gov, USGS, mempool.space and adsb.lol. On the web page it is sample data, and it says so | | |
| EVENT HORIZON: every ray is bent by the Schwarzschild metric, and the disk orbits as fast as gravity demands | | computed |
| DIAMOND: a round brilliant with 73 facets, counting the 16 on its edge (jewelers say 57), and the refraction of real diamond | | computed |
| SACANDAGA: sky colors from light scattering in air, haze and ozone | | computed |
| ORBIT: real city lights, seen from 420 km | NASA Earth Observatory, Black Marble 2016 | reference |
| KOI POND, OIL SLICK, DARK SIDE, COLOR BOMB, LIQUID CHROME: light through waves, thin films, glass, smoke and mirrors, ray by ray | | computed |
| CRUISE NIGHT: eight cars from their real dimensions. The '53 Corvette was only made in white with red inside. The '58 Fury was only sold in beige: the red one is the car from the movie. The '51 Mercury is a custom | factory color charts; [Jalopnik](https://jalopnik.com/2099650/stephen-king-christine-1958-plymouth-fury/) | reference |
| ASH AIRFOIL: the exact flow around a wing, if air had no friction | [Joukowski](https://en.wikipedia.org/wiki/Joukowsky_transform), 1910 | computed |
| JACKPOT: the odds on the panel are counted, all 8,000 combinations of them | | computed |

## Simplified on purpose

- A sprite lasts about ten times longer here than in the sky. The real one is over in the time the lamps need for a few changes.
- HOUSE LIGHTS: a minute stands for five. EMG: a second stands for a sixtieth. The night in BRAIN WAVES takes under two minutes.
- The moon crosses the lid in four minutes. The real one needs about twelve hours for the sky.
- Nothing flashes the whole keyboard or the whole lid more than three times a second, even where the real thing does. (Two shows that follow your music, BOOM and KITT, may do it on the laptop, but not on the page.) ATOMIC STROBES gets around that by letting twelve strobes take turns.
- The people, towns and schools in the stories are made up. Bald Mountain is real.

## What we got wrong

Fixed on December 27, 2026, when the numbers were checked again at their sources:

- The rabbit ran 1.6 times a second, all the way to the runway. It is twice, and it ends 1,000 feet before.
- The approach radar turned every 3.6 seconds. It is 4.8.
- MOONLIGHT counted average months, and could be off by twelve hours.
- UVB-76 "has buzzed since the 1970s". It has been on the air since then; the buzz came around 1990.
- RED SPRITE said that nobody had ever photographed one on purpose. Today people go out to do just that.
- "The egg really does flash." Only with a dye, in a lab.
- "22 wires in your hair." Most of them go elsewhere.
- EMG had the echo from the spine at 29 ms. That is a very tall person; 26 is closer to most of us.
- By day, AM RADIO played the same station wherever you were, and Chicago's was at an address it left in 2019.
- The cars were "in their own colors". Not the Fury.
