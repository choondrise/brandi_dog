# Standardizacija politika agenata

## Status

- Grana: `rework`
- Polazni commit: `42a7a2e7646323bfcaf0ecbe98fc598cf16d4870`
- Datum završne provjere: 29. srpnja 2026.
- Jezgra igre u direktoriju `brandi_dog/engine` nije mijenjana.

Ovaj dokument opisuje standardizaciju triju agenata korištenih u završnoj
evaluaciji diplomskog rada:

1. naprednog heurističkog agenta,
2. Monte Carlo agenta s nepotpunim informacijama,
3. PPO agenta.

Jednostavni `HeuristicAgent` ostaje izvor prirodnije politike zamjene karata.
Njegova politika igranja karata nije proglašena četvrtom evaluacijskom
politikom. Eksperimentalni `BeliefMonteCarloHeuristicAgent` i stari Monte Carlo
agent s potpunim informacijama također nisu dio ove kontrolirane usporedbe.

## Razlog promjene

Prije ove izmjene agenti nisu dijelili sve postupke koji nisu ključni dio
njihova načina odlučivanja. To je otežavalo tumačenje rezultata:

- napredni heuristički agent i PPO pričuvna politika nisu jednako birali kartu
  za zamjenu,
- Monte Carlo koristio je drugačiju redukciju akcija sedmice,
- neposredno heurističko rangiranje i završna evaluacija rollouta koristili su
  različite funkcije,
- izjednačene akcije nisu se uvijek razrješavale istim redoslijedom.

Cilj promjene nije izjednačiti glavne politike igranja. Heuristički agent i
dalje bira prema namjerama, Monte Carlo prema prosjeku rolloutova, a PPO prema
izlazu neuronske mreže. Standardizirani su ulazni uvjeti i pomoćni postupci kako
bi razlika rezultata što jasnije proizlazila iz tih triju načina odlučivanja.

## Jedan izvor zajedničkih pravila

Nova datoteka `brandi_dog/agents/standard_policy.py` sadrži:

- politiku zamjene karata,
- težine napredne heuristike,
- redukciju kombinatorno velikog skupa akcija sedmice,
- zajedničku funkciju vrijednosti stanja `heuristic_state_value`,
- vrednovanje prijelaza iz jednog stanja u drugo,
- determinističko razrješavanje izjednačenja,
- primjenu akcije za potrebe evaluacije bez automatskog dijeljenja nove runde,
- funkcije za napredak figura, aktivne figure, hvatanje, ulazak i dubinu
  završnog područja.

Postojeći `action_evaluation.py` sada izlaže kompatibilna sučelja nad tim
zajedničkim funkcijama. Time stari pozivi ne moraju duplicirati formule.

## Standardna politika zamjene

Politika je preuzeta iz jednostavnog heurističkog agenta jer uz sadržaj ruke
uzima u obzir i javno stanje ploče.

Kartama za izlazak iz početnog područja smatraju se as, kralj i joker.

1. Ako igrač ima barem dvije karte za izlazak, predaje jednu prema prioritetu
   as, kralj, joker.
2. Ako nema kartu za izlazak i nema vlastitu figuru izvan početnog područja,
   predaje najkorisniju kartu koja ne služi za izlazak prema redoslijedu:
   sedam, četiri, dečko, dama, 10, 9, 8, 6, 5, 3, 2.
3. U ostalim stanjima zadržava jače karte i predaje najslabiju prema poretku:
   2, 3, 5, 6, 8, 9, 10, dama, dečko, 4, 7, kralj, as, joker.
4. Primjerci istog ranga razrješavaju se manjim identifikatorom karte.

`HeuristicAgent`, `AdvancedHeuristicAgent`, PPO pričuvna politika i Monte Carlo
agent s nepotpunim informacijama pozivaju istu funkciju. Konfiguracijski
parametri kojima se prije mogla odabrati stara swap politika uklonjeni su iz
Monte Carlo i PPO sučelja. Time eksperimentalna konfiguracija više ne može
slučajno vratiti metodološku razliku.

## Zajednički skup kandidata

Za sva tri glavna agenta vrijedi sljedeći tok:

1. `GameEngine.legal_actions(state)` generira potpuni skup legalnih akcija.
2. Zajednička redukcija provjerava je li broj pomičnih figura tima veći od
   `simplify_seven_pawn_threshold`, čija je zadana vrijednost 4.
3. Ako prag nije prekoračen, zadržava se potpuni skup legalnih podjela sedmice.
4. Ako je prag prekoračen, akcije sedmice reduciraju se na legalne akcije u
   kojima jedna figura izvodi svih sedam koraka.
5. Ostale vrste akcija ostaju nepromijenjene.

Napredni heuristički agent nakon toga primjenjuje sustav namjera. Monte Carlo
heuristički rangira skup i zadržava prvih `top_k` akcija. PPO mreža boduje cijeli
reducirani skup. Razlika u konačnoj odluci stoga ostaje svojstvo samog agenta.

## Zajednička funkcija vrijednosti

Za javno stanje ploče \(H\) i promatrani tim \(T\) definirana je antisimetrična
funkcija:

\[
U(H,T) =
w_s\left(D_T-D_{\bar T}\right)
+ w_a\left(A_T-A_{\bar T}\right)
+ w_p\left(P_T-P_{\bar T}\right),
\]

gdje su:

- \(D_T\) zbroj dubina figura tima u završnim područjima,
- \(A_T\) broj figura tima izvan početnog područja,
- \(P_T\) ukupni napredak figura tima,
- \(\bar T\) protivnički tim,
- \(w_s\) težina završnog područja,
- \(w_p\) težina napretka,
- \(w_a=(w_{\mathrm{izlazak}}+w_{\mathrm{hvatanje}})/2\).

Za pobjedničko stanje vrijedi \(U(H,T)=10^6\), a za poraz
\(U(H,T)=-10^6\).

Napredak figure jednak je nuli u početnom području. Na glavnoj stazi računa se
u odnosu na vlastito početno polje i uvećava za duljinu staze nakon dovršenog
kruga. Figura u završnom području dobiva vrijednost `1000 + indeks`, zbog čega
je spremanje figure sigurno važnije od bilo kojeg položaja na glavnoj stazi.

Napredni heuristički agent neposrednu akciju vrednuje razlikom
\(U(H',T)-U(H,T)\), uz postojeće korekcije za izlazak, hvatanje, izbjegavanje
nepotrebnog novog kruga i čuvanje jokera. Monte Carlo istu funkciju koristi za
završno stanje svakog rollouta. Tako kratkoročno rangiranje i rollout evaluacija
više ne optimiziraju različite definicije dobrog stanja.

## Razrješavanje izjednačenja

Zajednički deterministički ključ redom koristi:

1. niži rang potrošene karte,
2. manji identifikator karte,
3. stabilnu tekstualnu reprezentaciju akcije.

Napredni heuristički agent koristi ključ među jednako bodovanim akcijama.
Monte Carlo ga koristi među akcijama s jednakim prosjekom rolloutova. PPO
dobiva kandidate poredane istim ključem, pa `argmax` u slučaju potpuno jednakih
izlaza mreže odabire istu determinističku prednost.

## Model dostupnih informacija

Sva tri agenta na mjestu stvarne odluke koriste samo informacije koje bi imao
stvarni igrač:

- vlastitu ruku,
- broj karata ostalih igrača,
- javne položaje figura,
- javno stanje runde i odbačene karte.

Napredna heuristika prima puni objekt `GameState`, ali standardne funkcije
rangiranja ne čitaju sadržaj tuđih ruku. PPO V2 enkoder sadržaj tuđih ruku
zamjenjuje brojem karata. Centralizirani kritičar smije koristiti potpunije
stanje samo tijekom treniranja; aktor ga ne dobiva pri izvođenju.

Monte Carlo za rollout mora konstruirati potpuno simulacijsko stanje. Vlastita
ruka ostaje nepromijenjena, dok se skrivene ruke i preostali skup za izvlačenje
ponovno uzorkuju uz očuvanje broja karata. Isti indeks rollouta koristi istu
determinizaciju za sve kandidate, čime se smanjuje varijanca njihove usporedbe.
To nije uvid u stvarne skrivene karte.

## Promjene po agentima

### `HeuristicAgent`

- uklonjena je lokalna kopija tablica za swap,
- zamjena delegira na `select_standard_swap_action`,
- politika igranja karata ostala je nepromijenjena.

### `AdvancedHeuristicAgent`

- koristi standardnu zamjenu,
- koristi zajedničku redukciju sedmica,
- težine i pomoćne funkcije premještene su u zajednički modul,
- izlaže `state_value` kao pristup zajedničkom \(U(H)\),
- neposredno rangiranje koristi razliku zajedničke funkcije vrijednosti,
- izjednačenja koristi zajednički deterministički ključ,
- sustav strateških namjera ostao je njegova posebnost.

### `ImperfectInformationMonteCarloAgent`

- uklonjen je odabir između starih swap politika,
- koristi isti standardni swap kao druga dva agenta,
- koristi isti početni legalni skup i istu redukciju sedmica kao napredna
  heuristika,
- `top_k` rangiranje koristi zajedničko heurističko vrednovanje,
- završni rollout koristi zajednički \(U(H)\),
- izjednačeni prosjeci rolloutova razrješavaju se standardnim ključem,
- determiniranje skrivenih karata, izbor rollout politike, broj kandidata i broj
  rolloutova ostali su Monte Carlo hiperparametri.

### PPO i `DeepLearningAgent`

- mreža, V2 enkoder, arhitektura i spremljene težine nisu mijenjani,
- swap i ostale netrenirane faze delegiraju na standardnu politiku,
- kandidatni skup i redukcija sedmice dolaze iz standardiziranog naprednog
  heurističkog adaptera,
- kandidati se prije `argmax` odabira deterministički poredaju,
- uklonjen je PPO CLI parametar `--swap-policy`.

## Utjecaj swap politike

Provedeno je reproducibilno uzorkovanje sa sjemenom `20260728`. Za svaku
veličinu ruke od 2 do 6 uzorkovano je 50.000 ruku iz stvarnog špila, zasebno za
stanje s aktivnom figurom i stanje bez aktivne figure.

| Karte u ruci | Postoji aktivna figura | Različita odluka |
|---:|:---:|---:|
| 2 | ne | 46,194% |
| 3 | ne | 51,970% |
| 4 | ne | 49,098% |
| 5 | ne | 45,722% |
| 6 | ne | 42,448% |
| 2 | da | 14,870% |
| 3 | da | 23,574% |
| 4 | da | 23,580% |
| 5 | da | 23,428% |
| 6 | da | 24,076% |

To su stope različitih odluka na uzorkovanim rukama, a ne procjene promjene
stope pobjeda. Pokazuju da razlika nije zanemariva, posebno kada igrač nema
figuru izvan početnog područja.

## Treba li ponovno trenirati PPO?

### Što je sigurno

Povijesna konfiguracija `runs/ppo_ranking_v2_seed1/run_config.json` navodi:

```json
"swap_policy": "heuristic"
```

PPO mreža trenirana je samo na odlukama u fazi `PLAY_LOOP`. Zamjenu karata za
PPO kontrolirani tim obavljao je `HeuristicAgent`. Prema tome, vlastiti swap
PPO tima tijekom 150.000 partija već odgovara sadašnjoj standardnoj politici.

Postojeći `actor_final.pt` može se tehnički i smisleno evaluirati u novom
standardiziranom okruženju bez ponovnog treniranja.

### Što se ne smije prešutjeti

Većina PPO kurikuluma koristila je tadašnji `AdvancedHeuristicAgent` kao
protivnika. Taj je protivnik imao staru swap politiku i staro vrednovanje
akcija. Swap protivnika mijenja stanja koja PPO posjećuje, redoslijed potrošnje
karata i konačne timske nagrade. Stoga nije točno tvrditi da je cijelo
okruženje treniranja bilo jednako sadašnjem standardiziranom okruženju.

Ispravna formulacija bez ponovnog treniranja jest:

> PPO kontrolirani tim tijekom treniranja koristio je standardnu heurističku
> politiku zamjene. Model je treniran protiv tadašnje verzije naprednog
> heurističkog protivnika, a nakon standardizacije evaluiran je kao zamrznuta
> politika u zajedničkom eksperimentalnom okruženju.

### Preporuka

- Za praktičnu uporabu i korektnu novu evaluaciju dovoljno je zadržati postojeći
  PPO aktor i ponovno izvesti sve usporedbe.
- Za najstrožu tvrdnju da su i treniranje i evaluacija izvedeni u potpuno
  standardiziranom okruženju treba pokrenuti novi PPO trening.
- Staro treniranje i njegove krivulje ostaju valjani povijesni rezultat stare
  verzije sustava. Ne smiju se miješati s novim evaluacijama bez jasne oznake.

## Koje evaluacije treba ponoviti

Ako diplomski rad treba opisivati kod s grane `rework`, treba ponovno izvesti:

1. `ppo-ablation`,
2. `main-agents`,
3. `mixed-teams`,
4. `mc-rollout-policy`,
5. `mc-budget`,
6. `mc-latency`.

Monte Carlo rollout-policy, budget i latency nisu izuzeci. Promijenjeni su
njegov kandidatni skup, redukcija sedmice, završna funkcija vrijednosti i
razrješavanje izjednačenja. Promjena redukcije utječe i na izmjerenu latenciju.

Kod PPO ablacije oba modela, nadzirani i PPO, moraju se ponovno evaluirati
protiv iste nove verzije naprednog heurističkog agenta i na istim sjemenima.
Nije valjano spojiti novu evaluaciju nadziranog modela sa starom PPO
evaluacijom spremljenom tijekom prvog treninga.

Stare CSV i JSON datoteke ostaju valjane samo za commit na kojem su nastale.
Nove rezultate treba spremiti u novi izlazni korijen, primjerice
`presentation/data/experiments-rework`.

## Priprema drugog računala

Za ponovljivost sva računala trebaju koristiti isti commit grane `rework`:

```bash
git clone git@github.com:choondrise/brandi_dog.git MastersThesis
cd MastersThesis
git fetch origin
git switch --track origin/rework

python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r presentation/requirements-evaluation.txt
python -m pip install --no-deps -e .
```

Provjera modela i izvoznog okruženja:

```bash
python -m presentation.thesis_experiments doctor --runtime-only
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pytest -q
```

Za NVIDIA računalo potrebno je instalirati PyTorch izdanje koje odgovara
lokalnoj CUDA verziji. `--device auto` koristi CUDA ako je dostupna, inače CPU.
Trenutačna implementacija automatskog odabira ne bira Apple MPS; na podržanom
Apple računalu može se eksplicitno pokušati `--device mps`.

## Pokretanje novog PPO treninga

Preporučena početna konfiguracija zadržava parametre prvog treninga, ali koristi
novi izlazni direktorij:

```bash
python -m brandi_dog.agents.ppo_ranking.train \
  --initial-model-path data/datasets/imitation_v2/ranking_model_v2.pt \
  --output-dir runs/ppo_ranking_rework_seed1 \
  --total-games 150000 \
  --games-per-batch 128 \
  --rollout-workers 4 \
  --torch-threads-per-worker 1 \
  --device auto \
  --seed 1 \
  --evaluation-games 500 \
  --final-evaluation-games 2000
```

Na računalu s dva logička procesora treba koristiti jedan ili najviše dva
rollout workera. Na računalu s osam logičkih procesora razumna početna
vrijednost je četiri. Veći broj treba prihvatiti tek nakon mjerenja, jer se
simulacija igre izvodi na CPU-u; GPU prvenstveno ubrzava ažuriranja neuronskih
mreža.

Nastavak prekinutog treninga:

```bash
python -m brandi_dog.agents.ppo_ranking.train \
  --initial-model-path data/datasets/imitation_v2/ranking_model_v2.pt \
  --output-dir runs/ppo_ranking_rework_seed1 \
  --total-games 150000 \
  --games-per-batch 128 \
  --rollout-workers 4 \
  --torch-threads-per-worker 1 \
  --device auto \
  --seed 1 \
  --resume runs/ppo_ranking_rework_seed1/checkpoints/trainer_periodic_latest.pt
```

Kod nastavka treba zadržati isti seed, model, izlazni direktorij i relevantne
hiperparametre.

### Više računala

Trener nije distribuiran između računala. Dva stroja ne mogu obrađivati
različite batcheve istog PPO runa i sigurno spajati gradijente ili checkpointe.

Moguće su dvije valjane uporabe više računala:

1. najbrže računalo izvodi glavni run sa seedom 1,
2. druga računala izvode neovisne runove sa seedovima 2, 3 i tako dalje.

Svaki neovisni run mora imati zaseban izlazni direktorij:

```text
runs/ppo_ranking_rework_seed1
runs/ppo_ranking_rework_seed2
runs/ppo_ranking_rework_seed3
```

Neovisni seedovi daju znatno jači dokaz stabilnosti postupka od jednog runa,
ali ne skraćuju vrijeme pojedinačnog treninga.

## Evaluacija novog modela

Nakon treninga postavlja se putanja novog aktora:

```bash
export BRANDI_THESIS_PPO_WEIGHTS="$PWD/runs/ppo_ranking_rework_seed1/checkpoints/actor_final.pt"
```

Prije dugih eksperimenata:

```bash
python -m presentation.thesis_experiments run \
  --suite main-agents \
  --smoke \
  --workers 2 \
  --output-root /tmp/brandi-rework-smoke
```

Primjer ponovnog izvođenja glavnih skupova:

```bash
python -m presentation.thesis_experiments run \
  --suite main-agents \
  --workers 4 \
  --output-root presentation/data/experiments-rework

python -m presentation.thesis_experiments run \
  --suite mixed-teams \
  --workers 4 \
  --output-root presentation/data/experiments-rework

python -m presentation.thesis_experiments run \
  --suite mc-rollout-policy \
  --workers 4 \
  --output-root presentation/data/experiments-rework

python -m presentation.thesis_experiments run \
  --suite mc-budget \
  --workers 4 \
  --output-root presentation/data/experiments-rework

python -m presentation.thesis_experiments run \
  --suite mc-latency \
  --workers 1 \
  --output-root presentation/data/experiments-rework
```

`mc-latency` se mora izvoditi sekvencijalno na istom računalu jer konkurentni
procesi i različit hardver čine vremena međusobno neusporedivima.

## Spremanje rezultata

Direktorij `runs/` i eksperimentalni rezultati namjerno su ignorirani u Gitu.
Novi višegigabajtni checkpointi i sirovi rezultati ne smiju se prisilno dodati
u javni repozitorij.

Za prijenos se mogu koristiti `scp`, privatna pohrana ili arhiva. Ako se novi
završni aktor naknadno želi objaviti kroz Git, treba zasebno odlučiti hoće li se
koristiti Git LFS ili precizna `.gitignore` iznimka samo za završnu datoteku.

## Provedene provjere

- `pytest -q`: 81 test prolazi.
- `python -m compileall`: svi promijenjeni moduli uspješno se kompiliraju.
- `git diff --check`: nema pogrešaka bjeline ni konflikata zakrpe.
- Eksperimentalni smoke plan: svih 52 od 52 ćelije završile su bez pogreške.
- Backend tvornički put za `Hard` agenta radi s novim Monte Carlo konstruktorom.
- `BeliefMonteCarloHeuristicAgent` i stari Monte Carlo agent prošli su osnovnu
  provjeru kompatibilnosti.

Lokalni `doctor` upozorio je da su globalno instalirani `numpy`, `matplotlib` i
`seaborn` stariji od deklariranih evaluacijskih verzija. To nije srušilo
testove ni smoke plan, ali prije dugih evaluacija treba koristiti čisto
virtualno okruženje i `presentation/requirements-evaluation.txt`.

## Završni zaključak

Standardizacija uklanja nekoliko skrivenih eksperimentalnih varijabli bez
uklanjanja identiteta agenata. Heuristika ostaje brz deterministički postupak,
Monte Carlo i dalje uspoređuje simulirane nastavke, a PPO i dalje uči politiku
iz podataka i timske nagrade.

Postojeći PPO aktor nije tehnički zastario jer je njegov tim već koristio
odabranu heurističku swap politiku. Ipak, novi trening predstavlja čišći
eksperiment jer će i protivnici, kandidatni skupovi i evaluacija stanja od prve
do posljednje partije odgovarati dokumentiranoj standardiziranoj verziji.

Za završnu znanstvenu usporedbu najvažnije je ne miješati rezultate različitih
commitova. Svaki rezultat treba biti vezan uz commit, seed, checkpoint,
manifest eksperimenta i verzije ovisnosti na kojima je nastao.
