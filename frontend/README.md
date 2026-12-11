# Brandi Dog Online Frontend

Mobile-first TypeScript and Vite client for the [FastAPI backend](../backend/README.md). It renders the lobby, board, hand, and interactive tutorial. The client previews moves and sends the selected action to the server, which applies the game rules and streams session updates over WebSocket.

## Run

```bash
cd frontend
npm install
npm run dev
```

Open the printed Vite URL. By default the frontend connects to port `8000` on the current hostname using the page's protocol.

To point at another backend:

```bash
VITE_API_BASE=http://localhost:8000 npm run dev
```

The WebSocket URL is derived from the same API base. Run `npm run build` to generate `dist/`.

## Browser assets

Card images are served from [`public/cards/`](public/cards). Filenames use the suit letter followed by the rank:

Expected filenames are:

```text
C2.png, C3.png, ..., C10.png, CJ.png, CQ.png, CK.png, CA.png
D2.png, D3.png, ..., D10.png, DJ.png, DQ.png, DK.png, DA.png
S2.png, S3.png, ..., S10.png, SJ.png, SQ.png, SK.png, SA.png
H2.png, H3.png, ..., H10.png, HJ.png, HQ.png, HK.png, HA.png
joker.png
```

If an image is missing, the UI falls back to the card label.

Sound effects are in [`public/sounds/`](public/sounds). The browser app manifest is in [`public/manifest.webmanifest`](public/manifest.webmanifest).
