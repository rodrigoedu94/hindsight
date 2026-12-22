import { afterEach, expect, it, vi } from "vitest";
import { HindsightClient } from "./hindsight";

const apiUrl = "https://api.example";
const endpoint = apiUrl + "/x";

// Some hosts ignore redirect: "manual" and return the final 200 response.
function followed(url: string): Response {
  return Object.defineProperties(new Response("ok"), {
    redirected: { value: true },
    url: { value: url },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

it("rejects a same-host downgrade even when fetch already followed it", async () => {
  const fetchMock = vi.fn().mockResolvedValueOnce(followed("http://api.example/x"));
  vi.stubGlobal("fetch", fetchMock);
  const client = new HindsightClient({ apiUrl, bank: "b" });
  await expect(client.req("GET", endpoint)).rejects.toThrow(
    "redirected to http://api.example and never reached Hindsight — plain http, refused"
  );
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

it("retries the original HTTPS endpoint when headers refresh after a downgrade", async () => {
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(followed("http://api.example/x"))
    .mockResolvedValueOnce(followed(apiUrl + "/new-path"));
  vi.stubGlobal("fetch", fetchMock);
  const client = new HindsightClient({
    apiUrl,
    bank: "b",
    headersProvider: async (refresh) => ({ "x-test": refresh ? "fresh" : "old" }),
  });
  const response = await client.req("GET", endpoint);
  expect(await response.text()).toBe("ok");
  expect(fetchMock.mock.calls.map(([url, init]) => [url, init.headers["x-test"]])).toEqual([
    [endpoint, "old"],
    [endpoint, "fresh"],
  ]);
});

it("drops credentials on same-host origin change and drops body headers on 303 POST redirect", async () => {
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(
      new Response(null, { status: 303, headers: { location: "https://api.example:8443/next" } })
    )
    .mockResolvedValueOnce(new Response("ok", { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  const client = new HindsightClient({
    apiUrl,
    apiToken: "tok",
    headers: { Cookie: "sid=1", "Content-Type": "application/json", "X-Keep": "yes" },
    bank: "b",
  });
  const response = await client.req("POST", endpoint, { hello: "world" });
  expect(await response.text()).toBe("ok");
  const [, secondInit] = fetchMock.mock.calls[1];
  expect(secondInit.method).toBe("GET");
  expect(secondInit.body).toBeUndefined();
  expect(secondInit.headers.Authorization).toBeUndefined();
  expect(secondInit.headers.Cookie).toBeUndefined();
  expect(secondInit.headers["Content-Type"]).toBeUndefined();
  expect(secondInit.headers["X-Keep"]).toBe("yes");
});
