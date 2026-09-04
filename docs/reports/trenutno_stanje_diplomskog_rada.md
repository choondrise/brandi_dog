# Trenutno stanje diplomskog rada i eksperimenata

**Datum pregleda:** 2. rujna 2026.
**Grana i polazna implementacija:** `rework`, commit `2240524` (`Standardize agent policies for fair evaluation`)

## 1. Koja je verzija rada najnovija?

U arhivi `FER/DIPLOMSKI/Diplomski_verzije/Verzije` najnovija je datoteka
`diplomski_rad_revidirana_verzija_v1.0.1.tex` od 28. srpnja 2026. To je, dakle,
najnovija **arhivirana** verzija, ali više nije sadržajno najnovija verzija rada.

Noviji radni tekst nalazi se u
`MastersThesis/presentation/diplomski_rad_revidirana_verzija_v1.0.0.tex`.
Iako u nazivu nosi oznaku `v1.0.0`, noviji je, ima 1921 umjesto 1865 redaka i
već sadrži standardizirani opis agenata te rezultate ponovljenih skupova
`main-agents`, `mixed-teams` i `ppo-ablation`. Naziv je zato varljiv.

**Preporuka:** radnu datoteku zasad tretirati kao izvor istine, a nakon dovršetka
Monte Carlo eksperimenata i završne redakcije arhivirati je kao `v1.0.2`.

## 2. Što je bilo pogrešno prije ponavljanja eksperimenata?

Nije točno da je glavna evaluacija umjesto naprednog heurističkog agenta koristila
jednostavni `HeuristicAgent`. Oznaka `heuristic` u eksperimentalnom sustavu i dalje
predstavlja `AdvancedHeuristicAgent`. Jednostavni agent poslužio je samo kao izvor
prirodnije, o stanju ploče ovisne politike zamjene karata.

Prije standardizacije postojale su prikrivene metodološke razlike:

- agenti nisu uvijek koristili istu politiku zamjene karata;
- Monte Carlo imao je drukčiju redukciju velikog skupa podjela sedmice;
- heuristički predodabir i završetak Monte Carlo rollouta nisu vrednovali stanje
  istom funkcijom;
- izjednačene akcije nisu se uvijek razrješavale jednakim redoslijedom;
- ranija Monte Carlo zamjena karata imala je i zasebno ispravljen problem s
  obradom skrivenih i odabranih, ali još nerazmijenjenih karata (`a532171`).
  Monte Carlo je prerano simulirao fazu zamjene prije dovršetka obaju odabira,
  što je moglo uzrokovati ovisnost rezultata o mjestu igrača i uporabu podataka
  koje agent u tom trenutku ne bi smio znati.

Commit `2240524` uveo je zajednički modul
`brandi_dog/agents/standard_policy.py`. Heuristički, Monte Carlo i PPO agent sada
dijele politiku zamjene, početni skup legalnih akcija, uvjetnu redukciju sedmice,
determinističko razrješavanje izjednačenja i pomoćne funkcije. Napredni
heuristički agent i Monte Carlo također koriste zajedničku funkciju vrijednosti
stanja `U(H)`. Jezgra igre u `brandi_dog/engine` nije mijenjana.

Glavne politike odlučivanja i dalje su različite: napredni heuristički agent bira
prema pravilima i namjerama, Monte Carlo prema prosjeku rolloutova, a PPO prema
izlazu neuronske mreže. Time standardizacija uklanja sporedne razlike, ali ne
izjednačuje same agente.

## 3. Status ponovljenih eksperimenata

Rezultati u `presentation/data/experiments-rework` trenutačno imaju ovaj status:

| Skup eksperimenata | Dovršeno | Status |
|---|---:|---|
| `main-agents` | 6200/6200 | dovršeno, bez pogrešaka |
| `mixed-teams` | 3750/3750 | dovršeno, bez pogrešaka |
| `ppo-ablation` | 4000/4000 | dovršeno, bez pogrešaka |
| `mc-rollout-policy` | 0/2250 | nije pokrenuto |
| `mc-budget` | 0/2000 | nije pokrenuto |
| `mc-latency` | 48/50 | nedostaju dvije partije |

Tri dovršena skupa ukupno sadrže 13 950 partija. Njihovi manifesti navode isti
otisak implementacije agenata, pa se mogu zajedno tumačiti.

Najvažniji dosadašnji nalazi su:

- u glavnoj usporedbi poredak je Monte Carlo, PPO, napredna heuristika, nasumični
  agent; Monte Carlo pobjeđuje PPO u 54,6%, a naprednu heuristiku u 54,8% partija;
- PPO pobjeđuje naprednu heuristiku u 54,0% partija;
- u uparenoj PPO ablaciji nadzirani model ostvaruje 42,95%, a završni PPO model
  54,65%; razlika je `+11,70` postotnih bodova uz 95-postotni interval
  `[8,90, 14,50]` i McNemarov `p = 6,93e-16`;
- u usporedbi sastava timova najveću točkastu procjenu ima `MM` (53,44%), zatim
  `PP` (51,36%), ali pojedinačne razlike sastava nakon Holmove korekcije nisu
  statistički značajne; aditivni model nije odbačen.

## 4. Treba li ponovno trenirati PPO?

Za završetak rada nije potrebno ponovno trenirati PPO, uz precizno navedeno
ograničenje. Postojeći `actor_final.pt` treniran je tijekom 150 000 partija, a
PPO tim je pri zamjeni koristio `HeuristicAgent`; upravo je ta politika postala
današnja zajednička politika zamjene. Naučena mreža pritom je upravljala potezima
u fazi igranja, a ne zamjenom karata.

Međutim, većinu protivnika u kurikulumu činila je tadašnja verzija
`AdvancedHeuristicAgent`, prije potpune standardizacije njegovih pomoćnih pravila.
Zato ne treba tvrditi da se i trening odvijao u današnjem potpuno
standardiziranom okruženju. Korektna formulacija jest:

> PPO kontrolirani tim tijekom treniranja koristio je današnju standardnu
> heurističku politiku zamjene. Model je treniran protiv tadašnje verzije
> naprednog heurističkog protivnika, a nakon standardizacije evaluiran je kao
> zamrznuta politika u zajedničkom eksperimentalnom okruženju.

Nova uparena ablacija dovoljan je dokaz doprinosa PPO faze za opseg ovog rada.
Novo treniranje bilo bi potrebno samo za jaču tvrdnju da su i trening i završna
evaluacija provedeni pod potpuno jednakom verzijom svih politika.

## 5. Koje simulacije još treba provesti?

Potrebno je dovršiti tri Monte Carlo skupa jer su promijenjeni kandidatni skup,
redukcija sedmice, završno vrednovanje rollouta i razrješavanje izjednačenja.
Stari rezultati tih skupova opisuju staru implementaciju i ne smiju se koristiti
kao rezultat trenutačnog sustava.

Minimalno preostaje 4252 partije:

1. svih 2250 partija skupa `mc-rollout-policy`;
2. svih 2000 partija skupa `mc-budget`;
3. dvije preostale partije skupa `mc-latency`, ali samo ako se nastavlja na istom
   računalu, u istom programskom okruženju i pod usporedivim opterećenjem.

Ako je 48 mjerenja latencije nastalo na drugom računalu ili pod bitno drukčijim
uvjetima, bolje je svih 50 mjerenja ponoviti u novom direktoriju. Latencije s
različitog hardvera nije metodološki opravdano spajati.

Preporučene naredbe iz korijena repozitorija su:

```bash
OUTPUT_ROOT=presentation/data/experiments-rework

python -m presentation.thesis_experiments run \
  --suite mc-rollout-policy --workers 4 --output-root "$OUTPUT_ROOT"

python -m presentation.thesis_experiments run \
  --suite mc-budget --workers 4 --output-root "$OUTPUT_ROOT"

python -m presentation.thesis_experiments run \
  --suite mc-latency --workers 1 --output-root "$OUTPUT_ROOT"

python -m presentation.thesis_experiments status \
  --suite all --output-root "$OUTPUT_ROOT"

python -m presentation.thesis_experiments aggregate \
  --suite all --output-root "$OUTPUT_ROOT"
```

`mc-latency` treba ostati na jednom radnom procesu. Prije izvođenja na više
računala treba commitati i zamrznuti trenutačne izmjene eksperimentalnog sustava
te na svakom računalu koristiti isti commit i iste modele.

## 6. Koje dijelove teksta treba doraditi?

| Dio rada | Trenutačno stanje i potrebna dorada |
|---|---|
| Poglavlje 3, prikaz prijelaza stanja | Arhivska verzija još sadrži TODO za točnu podjelu sedmice. U završnom opisu treba navesti konkretan slijed figura i koraka prikazan na slici. |
| 4.1 Arhitektura sustava | Ako dijagram prethodi standardizaciji, treba prikazati zajednički modul politika/pomoćnih funkcija između agenata i jezgre. |
| 4.3.2 Heuristički agent | Tekst iz arhivske `v1.0.1` treba zamijeniti novijim opisom: evaluirani agent je `AdvancedHeuristicAgent`, dok je zajednička zamjena preuzeta iz jednostavne heuristike. |
| 4.3.3 Monte Carlo agent | Arhivski opis je zastario. Mora sadržavati zajednički `U(H)`, standardnu redukciju sedmice, uparene determinizacije i zajedničko razrješavanje izjednačenja. |
| 4.3.4 PPO agent | Arhitektura i trening ostaju valjani, ali treba dodati prethodno navedenu povijesnu napomenu o verziji protivnika tijekom treninga. |
| 5.1–5.2 Metodologija i metrike | Nakon dovršetka svih skupova ažurirati ukupan broj partija i reviziju koda te jasno navesti da `heuristic` znači naprednu heuristiku. |
| 5.3.1–5.3.3 | Noviji radni tekst već sadrži rezultate ponovljenih `main-agents`, PPO ablacije i `mixed-teams`; treba ih prenijeti u konačnu arhiviranu verziju. |
| 5.3.4–5.3.6 | Brojevi, tablice, slike i zaključci za rollout politiku, budžet i latenciju još su iz stare implementacije. Zamijeniti ih tek nakon dovršetka novih skupova. |
| Poglavlja 6 i 7 | Završno uskladiti tek nakon novih Monte Carlo rezultata. Trenutačni tekst spaja nove glavne rezultate sa starim rezultatima osjetljivosti i latencije. |
| Hrvatski i engleski sažetak | Na kraju ponovno uskladiti poredak agenata i zaključke o rollout politici/budžetu s konačnim rezultatima. |

Odvojena datoteka
`presentation/sections/4_3_4_agent_strojno_ucenje.tex` starija je od ugrađenog
teksta u cijelom radu. Isto vrijedi za odvojene datoteke odjeljaka 5.3.4–5.3.6.
Prije predaje treba odrediti jedan izvor istine i sinkronizirati izvedene datoteke.
Sadržaj direktorija `presentation` trenutačno je većinom izuzet iz Git praćenja,
pa noviji radni tekst nije automatski zaštićen uobičajenom poviješću repozitorija.
To je dodatni razlog da se završni tekst i slike svjesno kopiraju u novu
arhiviranu verziju.

## 7. Preporučeni redoslijed završetka

1. Zamrznuti reviziju koda eksperimentalnog sustava.
2. Izvesti `mc-rollout-policy`, `mc-budget` i dovršiti ili ponoviti `mc-latency`.
3. Agregirati rezultate i izraditi nove tablice/slike za odjeljke 5.3.4–5.3.6.
4. Uskladiti poglavlja 6 i 7 te oba sažetka s konačnim nalazima.
5. Spremiti cijeli usklađeni tekst kao arhivsku verziju `v1.0.2`.
6. Provjeriti putanje slika: rad ih učitava iz `slike/`, dok se dio novih grafova
   trenutačno generira u `presentation/figures/generated`.
7. Napraviti završnu kompilaciju, provjeriti reference, popis slika/tablica,
   terminologiju i odsutnost TODO oznaka.

Zaključno, glavni komparativni rezultat i dokaz doprinosa PPO treniranja sada su
metodološki znatno čišći i već potkrijepljeni dovoljnim brojem partija. Rad nije
potrebno vraćati na novo PPO treniranje. Za zatvaranje eksperimentalnog dijela
nedostaju samo tri Monte Carlo skupa i naknadno usklađivanje dijelova teksta koji
se na njih oslanjaju.
