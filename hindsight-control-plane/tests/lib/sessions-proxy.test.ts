import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/hindsight-client", () => ({
  dataplaneBankUrl: (bankId: string, suffix: string) => `http://dataplane/${bankId}${suffix}`,
  getDataplaneHeaders: () => ({ Authorization: "Bearer test-token" }),
}));

import { proxySessionRequest } from "@/lib/sessions-proxy";

describe("proxySessionRequest", () => {
  beforeEach(() => {
    vi.spyOn(console, "error").mockImplementation(() => {});
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("returns parsed JSON payload on 200 responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ items: [{ session_id: "s1" }] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        })
      )
    );

    const response = await proxySessionRequest(
      new Request("http://localhost/api/banks/b1/sessions"),
      "b1",
      "/sessions",
      "GET",
      "list"
    );

    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ items: [{ session_id: "s1" }] });
  });

  it("preserves HTTP status and detail for JSON object error responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "Session not found" }), {
          status: 404,
          headers: { "content-type": "application/json" },
        })
      )
    );

    const response = await proxySessionRequest(
      new Request("http://localhost/api/banks/b1/sessions/missing"),
      "b1",
      "/sessions/missing",
      "GET",
      "get"
    );

    expect(response.status).toBe(404);
    expect(await response.json()).toEqual({
      error: "Failed to get session",
      detail: "Session not found",
    });
  });

  it("preserves HTTP status for non-JSON HTML errors without leaking body details", async () => {
    const htmlBody = "<html><body>Internal host 10.0.0.9 secret-token-xyz</body></html>";
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(htmlBody, {
          status: 502,
          headers: { "content-type": "text/html" },
        })
      )
    );

    const response = await proxySessionRequest(
      new Request("http://localhost/api/banks/b1/sessions"),
      "b1",
      "/sessions",
      "GET",
      "list"
    );

    const body = await response.json();
    expect(response.status).toBe(502);
    expect(body).toEqual({ error: "Failed to list sessions" });
    expect(JSON.stringify(body)).not.toContain("secret-token-xyz");
    expect(JSON.stringify(body)).not.toContain("<html");
    expect(console.error).not.toHaveBeenCalled();
  });

  it("preserves HTTP status for empty or JSON primitive error responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn()
        .mockResolvedValueOnce(new Response("", { status: 503 }))
        .mockResolvedValueOnce(new Response("null", { status: 502 }))
        .mockResolvedValueOnce(new Response(JSON.stringify("raw-upstream-secret"), { status: 502 }))
    );

    for (const expectedStatus of [503, 502, 502]) {
      const response = await proxySessionRequest(
        new Request("http://localhost/api/banks/b1/sessions/search?q=x"),
        "b1",
        "/sessions/search",
        "GET",
        "search"
      );
      const body = await response.json();
      expect(response.status).toBe(expectedStatus);
      expect(body).toEqual({ error: "Failed to search sessions" });
    }
  });

  it("returns 502 without leaking body when a 2xx response is not valid JSON", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response("<html>login required secret-cookie</html>", {
          status: 200,
          headers: { "content-type": "text/html" },
        })
      )
    );

    const response = await proxySessionRequest(
      new Request("http://localhost/api/banks/b1/sessions/s1", {
        method: "PATCH",
        body: JSON.stringify({ thoughts: false }),
      }),
      "b1",
      "/sessions/s1",
      "PATCH",
      "update"
    );

    const body = await response.json();
    expect(response.status).toBe(502);
    expect(body).toEqual({ error: "Failed to update session" });
    expect(JSON.stringify(body)).not.toContain("secret-cookie");
  });

  it("returns 500 when fetch rejects", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("ECONNREFUSED")));

    const response = await proxySessionRequest(
      new Request("http://localhost/api/banks/b1/sessions"),
      "b1",
      "/sessions",
      "GET",
      "list"
    );

    expect(response.status).toBe(500);
    expect(await response.json()).toEqual({ error: "Failed to list sessions" });
  });
});
