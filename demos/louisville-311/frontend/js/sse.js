// POST that answers with Server-Sent Events. EventSource cannot POST, so the
// stream is read with fetch + a reader (ported from wildfire-atlas ask()).
export async function postSSE(url, body, onEvent) {
  const resp = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"},
                                 body: JSON.stringify(body)});
  if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || resp.statusText);
  const reader = resp.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const {value, done} = await reader.read();
    if (done) break;
    buf += dec.decode(value, {stream: true});
    let cut;
    while ((cut = buf.indexOf("\n\n")) >= 0) {
      const raw = buf.slice(0, cut); buf = buf.slice(cut + 2);
      const ev = /^event: (.*)$/m.exec(raw)?.[1], dl = /^data: (.*)$/m.exec(raw)?.[1];
      if (ev && dl != null) onEvent(ev, JSON.parse(dl));
    }
  }
}
