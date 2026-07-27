# A.M.I. — Assistant Multitâche Intelligent

Assistant local hybride qui orchestre **deux moteurs** derrière une seule interface :

| Provider | Accès | Rôle | Quota |
|---|---|---|---|
| **Claude** | CLI `claude` en OAuth (`claude login`) — **aucune clé API** | code & technique | 150 req/mois |
| **Kimi** | API Moonshot (clé API, SDK `openai`) | discussion & analyse | 150 req/mois |

Mémoire persistante SQLite avec rappel sémantique (RAG), dashboard de quotas en
temps réel avec alertes 80 % / 95 %, et un skill Gmail (IMAP/SMTP).

![Interface](docs/screenshot.png)

---

## Démarrage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

claude login                 # authentifie le provider Claude (OAuth, pas de clé)
cp .env.example .env         # puis renseigne KIMI_API_KEY et les identifiants Gmail

python -m ami.main           # → http://127.0.0.1:8000
```

Testé sur Python 3.11 et 3.12.

Le premier lancement télécharge le modèle d'embeddings (~470 Mo). Sans réseau ou
sans `sentence-transformers`, A.M.I. démarre quand même : la mémoire bascule
automatiquement sur une recherche lexicale SQLite FTS5.

### Configuration

Tout se règle dans `ami/config/settings.yaml`. **Aucun secret n'y figure** : le
fichier ne contient que des références `${VAR}` résolues depuis `.env`, qui est
gitignoré.

| Variable | Rôle |
|---|---|
| `KIMI_API_KEY` | clé API Moonshot |
| `GMAIL_ADDRESS` / `GMAIL_APP_PASSWORD` | identifiants du skill Gmail |
| `AMI_HOST` / `AMI_PORT` / `AMI_DB_PATH` | réseau et emplacement de la base |
| `CLAUDE_BIN` | chemin du CLI `claude` s'il n'est pas dans le `PATH` |

---

## Fonctionnement

### 1. Orchestrateur

Chaque message est scoré sur des signaux techniques (blocs de code, traces
d'erreur, commandes shell, extensions de fichiers, technos nommées) moins des
signaux conversationnels. Au-delà de `code_threshold` (0.30), la demande part
chez Claude ; sinon chez Kimi.

```
"corrige ce bug python dans ma fonction async"   → score 1.00 → Claude
"à quoi sert le mot-clé `yield` en Python ?"     → score 0.62 → Claude
"raconte-moi une blague sur les chats"           → score 0.00 → Kimi
```

Forçage manuel : préfixer par `@claude` ou `@kimi`, ou choisir dans le menu de
l'interface. `GET /api/route?prompt=…` explique une décision sans consommer de
quota — c'est ce qui alimente l'aperçu sous la zone de saisie.

**Fallback automatique** dans trois cas : quota mensuel épuisé, provider
indisponible (CLI absent, clé manquante), ou erreur survenue *avant* le premier
token. Une fois le streaming commencé, aucune bascule — cela dupliquerait la
réponse à l'écran.

### 2. Quotas

Compteur par provider et par mois calendaire, persistant en SQLite. Seules les
requêtes réellement abouties sont comptées (`count_failed_requests: false`).
Au franchissement d'un palier, une alerte est diffusée à tous les clients
connectés via WebSocket.

### 3. Mémoire

Deux niveaux :

- **court terme** — les `history_window` derniers messages de la conversation,
  renvoyés tels quels au provider ;
- **long terme** — chaque message est découpé et encodé avec
  `paraphrase-multilingual-MiniLM-L12-v2` ; à chaque tour, les passages les plus
  proches (toutes conversations confondues, sauf la conversation courante) sont
  réinjectés dans le prompt système.

Le rappel est sémantique, pas lexical :

```
Stocké  : « Mon serveur de production tourne sur un VPS Hetzner avec 16 Go de RAM. »
Question: « combien de mémoire vive sur ma machine distante ? »   → rappelé (0.53)
Question: « raconte-moi une blague sur les chats »                → rien
```

Quand le RAG a tourné et ne trouve rien, A.M.I. ne rappelle rien. Le repli
lexical ne sert que si les embeddings sont indisponibles — sinon il injecterait
du bruit dans le prompt.

### 4. Skill Gmail

Lecture IMAP (récents, non lus, recherche plein texte) et envoi SMTP. Quand un
message évoque les emails, le skill injecte les messages pertinents dans le
prompt système, et le provider répond à partir de là.

**L'envoi est toujours une action explicite de l'utilisateur.** Le modèle peut
rédiger un brouillon, jamais l'expédier : `allow_model_initiated_send: false`
verrouille `skill.send(..., initiated_by="model")`, et l'envoi réel ne passe que
par le bouton de l'interface ou `POST /api/mail/send`.

---

## API

| Méthode | Route | Rôle |
|---|---|---|
| `WS` | `/ws/chat` | chat en streaming + alertes quota |
| `GET` | `/api/health` | état des providers, skills, mémoire (sondes en parallèle) |
| `GET` | `/api/quotas` | dashboard temps réel |
| `GET` | `/api/route?prompt=` | explique le routage, sans consommer de quota |
| `GET` `POST` | `/api/conversations` | liste / création |
| `GET` `DELETE` | `/api/conversations/{id}` | messages / suppression |
| `GET` | `/api/memory/search?q=&k=` | recherche dans la mémoire |
| `GET` | `/api/mail?limit=&unread=&q=` | boîte de réception |
| `POST` | `/api/mail/send` | envoi (action utilisateur) |
| `GET` | `/api/config` | configuration, secrets masqués |

Protocole WebSocket — le client envoie
`{"type":"chat","content":"…","conversation_id":1,"provider":null}` et reçoit une
séquence `conversation` → `route` → `token`* → `done`, plus `fallback`, `error`
ou `quota_alert` selon les cas.

---

## Structure

```
ami/
├── core/
│   ├── claude_cli_adapter.py   # subprocess `claude --print`, parsing JSONL
│   ├── kimi_api_client.py      # AsyncOpenAI → api.moonshot.cn
│   ├── orchestrator.py         # routage, fallback, assemblage du contexte
│   ├── memory.py               # SQLite + RAG sentence-transformers
│   ├── quota_tracker.py        # compteurs mensuels + alertes
│   ├── config.py               # settings.yaml + expansion ${VAR}
│   ├── db.py                   # connexion SQLite partagée
│   └── types.py                # dataclasses communes
├── skills/gmail.py             # IMAP + SMTP
├── static/                     # UI vanilla (HTML/CSS/JS, zéro dépendance)
├── config/settings.yaml
└── main.py                     # FastAPI + WebSocket
```

`config.py`, `db.py` et `types.py` s'ajoutent à la structure demandée : ils
factorisent la configuration, la connexion SQLite et les types partagés entre
mémoire et quotas.

---

## Tests

```bash
pytest -q          # 53 tests
```

Couvre le routage (y compris les faux positifs de sous-chaîne — « port » dans
« important »), les compteurs et alertes de quota, la persistance et le rappel
sémantique de la mémoire, le parsing JSONL du CLI Claude via un faux binaire, la
classification des erreurs d'auth, le fallback entre providers, le parsing MIME
et le verrou d'envoi Gmail, et les endpoints HTTP.

---

## Sécurité

- `.env` est gitignoré ; `settings.yaml` ne contient que des références `${VAR}`.
  Un test (`test_shipped_settings_have_no_secrets`) échoue si un secret est
  introduit dans le YAML versionné.
- `/api/config` masque systématiquement `api_key`, `app_password`, `token`…
- Le CLI Claude est lancé via `create_subprocess_exec` — pas de shell — et le
  prompt passe par **stdin**, jamais par `argv`.
- Les outils du CLI (`Bash`, `Edit`, `Write`, `WebFetch`…) sont désactivés :
  A.M.I. utilise Claude comme moteur de texte, pas comme agent ayant accès à la
  machine. `setting_sources: ""` empêche l'héritage des réglages Claude Code
  locaux (CLAUDE.md, skills, hooks, MCP).
- `ANTHROPIC_API_KEY` est retirée de l'environnement du sous-processus pour
  garantir que l'abonnement OAuth est bien utilisé.
- L'UI échappe tout le HTML avant le rendu Markdown.
- Un mot de passe d'application Gmail transmis en clair (chat, ticket, capture)
  doit être révoqué et régénéré sur
  <https://myaccount.google.com/apppasswords> : il donne un accès complet en
  lecture et en envoi à la boîte.
