// Every request goes to the same single container (the default name of getContainer), which runs
// the FastAPI server from the Dockerfile. The Worker's secrets become the container's environment.
import { Container, getContainer } from "@cloudflare/containers";

// What server.py needs (see README, "Deploying"); optional ones may be left unset.
const PASS = [
  "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "ADMIN_TOKEN", "SUPABASE_URL", "DATABASE_PASSWORD",
  "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL",
  "MODEL_ID", "WRITER_EFFORT", "FALLBACK_MODEL", "PROVIDER", "JEV_MODEL", "SUPABASE_POOLER", "TRACE",
] as const;

interface Env extends Partial<Record<(typeof PASS)[number], string>> {
  APP: DurableObjectNamespace<App>;
}

export class App extends Container<Env> {
  defaultPort = 8080;
  // Asleep after 2 h without a request (participants' pages poll every few seconds, so never
  // mid-session). Waking takes a few seconds; nothing is billed while asleep.
  sleepAfter = "2h";
  enableInternet = true;                 // OpenRouter, Supabase, Langfuse

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    this.envVars = Object.fromEntries(PASS.flatMap((k) => (env[k] ? [[k, env[k] as string]] : [])));
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    // POST /__restart?token=ADMIN_TOKEN stops the container; the next request starts it again with the
    // Worker's current vars and secrets. Needed after changing them: a deploy swaps the image but
    // keeps the environment the container was first started with. Ends any session in progress.
    if (url.pathname === "/__restart") {
      if (request.method !== "POST" || !env.ADMIN_TOKEN || url.searchParams.get("token") !== env.ADMIN_TOKEN) {
        return new Response("Not found.", { status: 404 });
      }
      await getContainer(env.APP).stop();
      return Response.json({ restarting: true });
    }
    // the public address, for the page's link-preview tags (server.py, index)
    const headers = new Headers(request.headers);
    headers.set("x-forwarded-host", url.host);
    headers.set("x-forwarded-proto", url.protocol.replace(":", ""));
    return getContainer(env.APP).fetch(new Request(request, { headers }));
  },
};
