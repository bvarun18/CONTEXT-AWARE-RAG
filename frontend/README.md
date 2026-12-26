# ContextRAG frontend

Responsive React + TypeScript workspace for document uploads, grounded Q&A, and source inspection.

## Run locally

```sh
npm install
npm run dev
```

The API defaults to `http://127.0.0.1:8000`. Set `VITE_API_URL` to override it. For same-origin development requests, set `VITE_API_URL=/api`; Vite proxies `/api` to `VITE_API_PROXY_TARGET` (default `http://127.0.0.1:8000`) and removes the `/api` prefix.

Run `npm run build` and `npm run lint` to validate the frontend.
