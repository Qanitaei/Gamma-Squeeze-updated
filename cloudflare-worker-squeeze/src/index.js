/**
 * Gamma Squeeze Data API — Cloudflare Worker
 *
 * Binding pattern (same idea as D1 `env.MY_DB`):
 *   env.GAMMASQUEEZE →  R2 bucket `gammasqueeze`
 *   env.KV            →  Cloudflare KV namespace `gamma-squeeze-data` (fallback)
 *
 * Worker: https://gamma-squeeze-data-icy-shadow-db40.2s6m8rz8fc.workers.dev/
 * OpenAPI 3.0.3 at `/` and `/openapi.json`.
 */

import OPENAPI from "../openapi.json";

/** @typedef {{ success?: boolean, symbol?: string, squeeze_probability?: number, [k: string]: any }} SqueezeRow */

/**
 * @typedef {Object} Env
 * @property {R2Bucket} [GAMMASQUEEZE] Bound to R2 bucket `gammasqueeze`
 * @property {KVNamespace} KV  Bound to KV namespace `gamma-squeeze-data`
 * @property {string} [WORKER_URL]
 * @property {string} [NAMESPACE_NAME]
 * @property {string} [ALLOWED_ORIGINS] Comma-separated origin allowlist (no `*`)
 */

const NAMESPACE_NAME = "gamma-squeeze-data";
const WORKER_URL = "https://gamma-squeeze-data-icy-shadow-db40.2s6m8rz8fc.workers.dev";
const TICKER_PATTERN = "[A-Z.]{1,10}";
/** Date-only forecast keys: AAPL/forecast/2026-08-06 (no T061106Z suffixes) */
const DATE_PATTERN = "\\d{4}-\\d{2}-\\d{2}";

/**
 * CORS allowlist — never reflect arbitrary Origin.
 * Set ALLOWED_ORIGINS in wrangler `[vars]` (comma-separated). Empty = same-origin only (no ACAO).
 * @param {Request} request
 * @param {Env} env
 */
function corsHeadersFor(request, env) {
  const base = {
    "Access-Control-Allow-Methods": "GET, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization, X-API-Key",
    "Vary": "Origin",
  };
  const raw = (env && env.ALLOWED_ORIGINS) || "";
  const allowed = String(raw)
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const origin = request.headers.get("Origin");
  if (origin && allowed.includes(origin)) {
    return { ...base, "Access-Control-Allow-Origin": origin };
  }
  // No wildcard. Browser cross-origin reads require an explicit allowlist entry.
  return base;
}

/**
 * @param {unknown} data
 * @param {number} [status]
 * @param {Record<string, string>} [extraHeaders]
 */
function json(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data, null, 2), {
    status,
    headers: {
      ...extraHeaders,
      "content-type": "application/json; charset=utf-8",
      "cache-control": "public, max-age=60",
    },
  });
}

const R2_BUCKET_NAME = "gammasqueeze";

function parseStored(raw) {
  if (raw == null || raw === "") return null;
  try {
    return JSON.parse(raw);
  } catch {
    try {
      const fixed = String(raw)
        .replace(/\bNaN\b/g, "null")
        .replace(/\b-?Infinity\b/g, "null");
      return JSON.parse(fixed);
    } catch {
      return { raw };
    }
  }
}

/**
 * Read JSON from R2 bucket gammasqueeze, then the KV namespace gamma-squeeze-data.
 * @param {Env} env
 * @param {string} key
 * @returns {Promise<any | null>}
 */
async function kvGet(env, key) {
  if (env.GAMMASQUEEZE) {
    const object = await env.GAMMASQUEEZE.get(key);
    if (object) return parseStored(await object.text());
  }
  if (!env.KV) return null;
  return parseStored(await env.KV.get(key));
}

/**
 * List up to 100 keys. Prefer the gammasqueeze R2 bucket.
 * @param {Env} env
 * @param {string} [prefix]
 */
async function kvListRows(env, prefix = "") {
  if (env.GAMMASQUEEZE) {
    const listed = await env.GAMMASQUEEZE.list({ prefix, limit: 100 });
    const objects = listed.objects || [];
    if (objects.length || !env.KV) {
      return {
        success: true,
        binding: "GAMMASQUEEZE",
        bucket: R2_BUCKET_NAME,
        namespace: NAMESPACE_NAME,
        prefix,
        list_complete: !listed.truncated,
        cursor: listed.cursor || "",
        results: objects.map((o) => ({
          key: o.key,
          size: o.size,
          uploaded: o.uploaded,
        })),
      };
    }
  }
  if (!env.KV) {
    return { success: false, error: "Storage binding missing", results: [] };
  }
  const listed = await env.KV.list({ prefix, limit: 100 });
  const results = (listed.keys || []).map((k) => ({
    key: k.name,
    expiration: k.expiration,
    metadata: k.metadata,
  }));
  return {
    success: true,
    binding: "KV",
    namespace: NAMESPACE_NAME,
    prefix,
    list_complete: listed.list_complete,
    cursor: listed.cursor,
    results,
  };
}

/** @param {string} baseUrl */
function buildRetrievals(baseUrl) {
  const items = [];
  for (const [path, methods] of Object.entries(OPENAPI.paths || {})) {
    for (const [method, spec] of Object.entries(methods)) {
      items.push({
        method: method.toUpperCase(),
        path,
        operationId: spec.operationId,
        summary: spec.summary,
        href: `${baseUrl}${path}`,
      });
    }
  }
  return items;
}

/**
 * @param {Env} env
 * @param {string} baseUrl
 */
function buildHealth(env, baseUrl) {
  return {
    success: true,
    openapi: "3.0.3",
    service: "gamma-squeeze-data",
    binding: "GAMMASQUEEZE",
    bucket: R2_BUCKET_NAME,
    namespace: NAMESPACE_NAME,
    r2_connected: Boolean(env.GAMMASQUEEZE),
    r2_bucket: R2_BUCKET_NAME,
    kv_connected: Boolean(env.KV),
    worker: WORKER_URL,
    openapi_url: `${baseUrl}/openapi.json`,
    base44_import_url: `${baseUrl}/openapi.json`,
    retrievals_url: `${baseUrl}/retrievals`,
    env_pattern: "env.GAMMASQUEEZE  // R2 bucket gammasqueeze",
    routes: [
      "/health",
      "/openapi.json",
      "/retrievals",
      "/v1/index",
      "/v1/keys",
      "/v1/scans/phase14/latest",
      "/v1/scans/phase14/findings",
      "/v1/scans/phase14/{YYYY-MM-DD}",
      "/v1/scans/phase14/by-date/{YYYY-MM-DD}/runs",
      "/v1/scans/grand_positioning/latest",
      "/v1/scans/grand_positioning/findings",
      "/v1/scans/grand_positioning/{YYYY-MM-DD}",
      "/v1/{symbol}/pipeline/latest",
      "/v1/{symbol}/pipeline/summary",
      "/v1/{symbol}/pipeline/{YYYY-MM-DD}",
      "/v1/{symbol}/grand/latest",
      "/v1/{symbol}/grand/{YYYY-MM-DD}",
      "/v1/{symbol}/dex/latest",
      "/v1/{symbol}/dex/{YYYY-MM-DD}",
      "/v1/{symbol}/pcr/latest",
      "/v1/{symbol}/pcr/{YYYY-MM-DD}",
      "/v1/{symbol}/forecast/latest",
      "/v1/{symbol}/forecast/{YYYY-MM-DD}",
      "/v1/extractions/{YYYY-MM-DD}",
      "/v1/extractions/{YYYY-MM-DD}/runs",
      "/v1/forecasts/index",
    ],
    kv_key_format: {
      index: "index",
      scan_latest: "scans/phase14_pipeline/latest",
      scan_findings: "scans/phase14_pipeline/findings",
      scan_dated: "scans/phase14_pipeline/{YYYY-MM-DD}",
      scan_day_runs: "scans/phase14_pipeline/by-date/{YYYY-MM-DD}/runs",
      grand_positioning_latest: "scans/grand_positioning/latest",
      grand_positioning_findings: "scans/grand_positioning/findings",
      grand_positioning_dated: "scans/grand_positioning/{YYYY-MM-DD}",
      symbol_pipeline: "{TICKER}/pipeline/latest",
      symbol_pipeline_summary: "{TICKER}/pipeline/summary",
      symbol_pipeline_dated: "{TICKER}/pipeline/{YYYY-MM-DD}",
      symbol_grand: "{TICKER}/grand/latest",
      symbol_grand_dated: "{TICKER}/grand/{YYYY-MM-DD}",
      symbol_dex: "{TICKER}/dex/latest",
      symbol_dex_dated: "{TICKER}/dex/{YYYY-MM-DD}",
      symbol_pcr: "{TICKER}/pcr/latest",
      symbol_pcr_dated: "{TICKER}/pcr/{YYYY-MM-DD}",
      forecast_latest: "{TICKER}/latest",
      forecast_dated: "{TICKER}/forecast/{YYYY-MM-DD}",
      extraction_symbol: "extractions/{YYYY-MM-DD}/{TICKER}",
      extraction_index: "extractions/{YYYY-MM-DD}/index",
      extraction_day_runs: "extractions/{YYYY-MM-DD}/runs",
      forecasts_catalog: "forecasts/index",
    },
  };
}

export default {
  /**
   * @param {Request} request
   * @param {Env} env
   */
  async fetch(request, env) {
    const cors = corsHeadersFor(request, env);
    const respond = (data, status = 200) => json(data, status, cors);
    const missing = (msg) => respond({ success: false, error: msg }, 404);

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: cors });
    }
    if (request.method !== "GET") {
      return respond({ success: false, error: "Method not allowed" }, 405);
    }

    const url = new URL(request.url);
    const baseUrl = `${url.protocol}//${url.host}`;
    const path = url.pathname.replace(/\/+$/, "") || "/";

    // OpenAPI 3.0 at root
    if (path === "/" || path === "/openapi.json") {
      return respond({
        ...OPENAPI,
        servers: [{ url: baseUrl, description: "Production R2 bucket gammasqueeze" }],
      });
    }

    if (path === "/health") {
      return respond(buildHealth(env, baseUrl));
    }

    if (path === "/retrievals") {
      const items = buildRetrievals(baseUrl);
      return respond({
        success: true,
        count: items.length,
        openapi: "3.0.3",
        base44: { openapi_import_url: `${baseUrl}/openapi.json` },
        items,
      });
    }

    // KV list — same shape idea as:
    //   await env.MY_DB.prepare("SELECT … LIMIT 100").run()
    //   await env.KV.list({ limit: 100 })
    if (path === "/v1/keys") {
      const prefix = url.searchParams.get("prefix") || "";
      return respond(await kvListRows(env, prefix));
    }

    if (path === "/v1" || path === "/v1/index") {
      const index = (await kvGet(env, "index")) || {
        success: true,
        service: "gamma-squeeze-data",
        namespace: NAMESPACE_NAME,
        binding: "KV",
        openapi: "3.0.3",
        endpoints: buildHealth(env, baseUrl).routes,
      };
      return respond(index);
    }

    if (path === "/v1/scans/phase14/latest") {
      const payload = await kvGet(env, "scans/phase14_pipeline/latest");
      if (!payload) return missing("No phase14 pipeline scan uploaded");
      return respond(payload);
    }

    if (path === "/v1/scans/phase14/findings") {
      const payload = await kvGet(env, "scans/phase14_pipeline/findings");
      if (!payload) return missing("No phase14 findings uploaded");
      return respond(payload);
    }

    if (path === "/v1/scans/grand_positioning/latest") {
      const payload = await kvGet(env, "scans/grand_positioning/latest");
      if (!payload) return missing("No grand positioning scan uploaded");
      return respond(payload);
    }

    if (path === "/v1/scans/grand_positioning/findings") {
      const payload = await kvGet(env, "scans/grand_positioning/findings");
      if (!payload) return missing("No grand positioning findings uploaded");
      return respond(payload);
    }

    if (path === "/v1/forecasts/index") {
      const payload = await kvGet(env, "forecasts/index");
      if (!payload) return missing("No forecasts catalog uploaded");
      return respond(payload);
    }

    const scanDayRunsRe = new RegExp(
      `^/v1/scans/phase14/by-date/(${DATE_PATTERN})/runs$`,
    );
    const scanHistoricalRe = new RegExp(
      `^/v1/scans/phase14/(${DATE_PATTERN})$`,
    );
    const grandPosDatedRe = new RegExp(
      `^/v1/scans/grand_positioning/(${DATE_PATTERN})$`,
    );
    const dayRunsRe = new RegExp(`^/v1/extractions/(${DATE_PATTERN})/runs$`);
    const extractionIndexRe = new RegExp(`^/v1/extractions/(${DATE_PATTERN})$`);
    const pipelineLatestRe = new RegExp(
      `^/v1/(${TICKER_PATTERN})/pipeline/latest$`,
    );
    const pipelineSummaryRe = new RegExp(
      `^/v1/(${TICKER_PATTERN})/pipeline/summary$`,
    );
    // Date-only: /v1/AAPL/pipeline/2026-08-06 (no T153655Z)
    const pipelineHistoricalRe = new RegExp(
      `^/v1/(${TICKER_PATTERN})/pipeline/(${DATE_PATTERN})$`,
    );
    const grandLatestRe = new RegExp(`^/v1/(${TICKER_PATTERN})/grand/latest$`);
    const grandDatedRe = new RegExp(
      `^/v1/(${TICKER_PATTERN})/grand/(${DATE_PATTERN})$`,
    );
    const dexLatestRe = new RegExp(`^/v1/(${TICKER_PATTERN})/dex/latest$`);
    const dexDatedRe = new RegExp(
      `^/v1/(${TICKER_PATTERN})/dex/(${DATE_PATTERN})$`,
    );
    const pcrLatestRe = new RegExp(`^/v1/(${TICKER_PATTERN})/pcr/latest$`);
    const pcrDatedRe = new RegExp(
      `^/v1/(${TICKER_PATTERN})/pcr/(${DATE_PATTERN})$`,
    );
    const latestRe = new RegExp(`^/v1/(${TICKER_PATTERN})/forecast/latest$`);
    const datedRe = new RegExp(
      `^/v1/(${TICKER_PATTERN})/forecast/(${DATE_PATTERN})$`,
    );

    let m = path.match(scanDayRunsRe);
    if (m) {
      const payload = await kvGet(
        env,
        `scans/phase14_pipeline/by-date/${m[1]}/runs`,
      );
      if (!payload) return missing(`No phase14 runs for ${m[1]}`);
      return respond(payload);
    }

    m = path.match(scanHistoricalRe);
    if (m) {
      const payload = await kvGet(env, `scans/phase14_pipeline/${m[1]}`);
      if (!payload) return missing(`No phase14 scan ${m[1]}`);
      return respond(payload);
    }

    m = path.match(grandPosDatedRe);
    if (m) {
      const payload = await kvGet(env, `scans/grand_positioning/${m[1]}`);
      if (!payload) return missing(`No grand positioning scan ${m[1]}`);
      return respond(payload);
    }

    m = path.match(dayRunsRe);
    if (m) {
      const payload = await kvGet(env, `extractions/${m[1]}/runs`);
      if (!payload) return missing(`No extraction runs for ${m[1]}`);
      return respond(payload);
    }

    m = path.match(extractionIndexRe);
    if (m) {
      const payload = await kvGet(env, `extractions/${m[1]}/index`);
      if (!payload) return missing(`No extraction index for ${m[1]}`);
      return respond(payload);
    }

    m = path.match(pipelineLatestRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      /** @type {SqueezeRow | null} */
      const payload = await kvGet(env, `${symbol}/pipeline/latest`);
      if (!payload) return missing(`No pipeline findings for ${symbol}`);
      return respond(payload);
    }

    m = path.match(pipelineSummaryRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      const payload = await kvGet(env, `${symbol}/pipeline/summary`);
      if (!payload) return missing(`No pipeline summary for ${symbol}`);
      return respond(payload);
    }

    m = path.match(pipelineHistoricalRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      const date = m[2];
      const payload = await kvGet(env, `${symbol}/pipeline/${date}`);
      if (!payload) return missing(`No pipeline for ${symbol} on ${date}`);
      return respond(payload);
    }

    m = path.match(grandLatestRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      const payload = await kvGet(env, `${symbol}/grand/latest`);
      if (!payload) return missing(`No grand positioning for ${symbol}`);
      return respond(payload);
    }

    m = path.match(grandDatedRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      const date = m[2];
      const payload = await kvGet(env, `${symbol}/grand/${date}`);
      if (!payload) return missing(`No grand positioning for ${symbol} on ${date}`);
      return respond(payload);
    }

    m = path.match(dexLatestRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      const payload = await kvGet(env, `${symbol}/dex/latest`);
      if (!payload) return missing(`No Grand DEX for ${symbol}`);
      return respond(payload);
    }

    m = path.match(dexDatedRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      const date = m[2];
      const payload = await kvGet(env, `${symbol}/dex/${date}`);
      if (!payload) return missing(`No Grand DEX for ${symbol} on ${date}`);
      return respond(payload);
    }

    m = path.match(pcrLatestRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      const payload = await kvGet(env, `${symbol}/pcr/latest`);
      if (!payload) return missing(`No Grand PCR for ${symbol}`);
      return respond(payload);
    }

    m = path.match(pcrDatedRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      const date = m[2];
      const payload = await kvGet(env, `${symbol}/pcr/${date}`);
      if (!payload) return missing(`No Grand PCR for ${symbol} on ${date}`);
      return respond(payload);
    }

    m = path.match(latestRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      /** @type {SqueezeRow | null} */
      const payload = await kvGet(env, `${symbol}/latest`);
      if (!payload) return missing(`No latest forecast for ${symbol}`);
      return respond(payload);
    }

    m = path.match(datedRe);
    if (m) {
      const symbol = m[1].toUpperCase();
      const date = m[2];
      const payload = await kvGet(env, `${symbol}/forecast/${date}`);
      if (!payload) return missing(`No forecast for ${symbol} on ${date}`);
      return respond(payload);
    }

    return missing(`Unknown path: ${path}`);
  },
};