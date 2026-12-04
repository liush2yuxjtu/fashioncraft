// Dedicated Web Worker running FashionCraft WebAssembly CPU VBD+OGC simulation
// off the main thread so camera orbit, sliders and 2D pan/zoom stay at 60 FPS.

import init, {
  DrapeSession,
  importDxfToTemplateJson,
  listPresetsJson,
  version,
} from "./pkg/fashioncraft_wasm.js";

let session = null;

function serializeScene(ses) {
  const clothPositions = ses.clothPositions();
  const clothNormals = ses.clothNormals();
  const clothColors = ses.clothColors();
  const clothIndices = ses.clothIndices();
  const avatarPositions = ses.avatarPositions();
  const avatarNormals = ses.avatarNormals();
  const avatarIndices = ses.avatarIndices();
  const summary = JSON.parse(ses.summaryJson());
  const patternSvg = ses.patternSvg();

  return {
    payload: {
      summary,
      patternSvg,
      clothPositions,
      clothNormals,
      clothColors,
      clothIndices,
      avatarPositions,
      avatarNormals,
      avatarIndices,
    },
    transfer: [
      clothPositions.buffer,
      clothNormals.buffer,
      clothColors.buffer,
      clothIndices.buffer,
      avatarPositions.buffer,
      avatarNormals.buffer,
      avatarIndices.buffer,
    ],
  };
}

self.onmessage = async (event) => {
  const { id, type, data } = event.data;
  try {
    if (type === "init") {
      await init();
      self.postMessage({
        id,
        ok: true,
        result: {
          version: version(),
          presets: JSON.parse(listPresetsJson()),
        },
      });
      return;
    }

    if (type === "load") {
      if (session) {
        session.free();
        session = null;
      }
      const { source, json, bodyJson, simOptionsJson } = data;
      session =
        source === "template"
          ? DrapeSession.fromTemplate(json, bodyJson ?? null, simOptionsJson ?? null)
          : DrapeSession.fromSpec(json, bodyJson ?? null, simOptionsJson ?? null);
      const { payload, transfer } = serializeScene(session);
      self.postMessage({ id, ok: true, result: payload }, transfer);
      return;
    }

    if (type === "importDxf") {
      const templateJson = importDxfToTemplateJson(data.dxfText);
      self.postMessage({ id, ok: true, result: { templateJson } });
      return;
    }

    if (!session) {
      throw new Error("No active draping session");
    }

    if (type === "step") {
      const report = JSON.parse(session.step(data?.count ?? 1));
      const clothPositions = session.clothPositions();
      const clothNormals = session.clothNormals();
      self.postMessage(
        {
          id,
          ok: true,
          result: { report, clothPositions, clothNormals },
        },
        [clothPositions.buffer, clothNormals.buffer]
      );
      return;
    }

    if (type === "reset") {
      session.reset();
      const clothPositions = session.clothPositions();
      const clothNormals = session.clothNormals();
      const summary = JSON.parse(session.summaryJson());
      self.postMessage(
        {
          id,
          ok: true,
          result: { summary, clothPositions, clothNormals },
        },
        [clothPositions.buffer, clothNormals.buffer]
      );
      return;
    }

    if (type === "check") {
      self.postMessage({
        id,
        ok: true,
        result: { report: JSON.parse(session.checkGarmentJson()) },
      });
      return;
    }

    if (type === "comfort") {
      self.postMessage({
        id,
        ok: true,
        result: { report: JSON.parse(session.comfortJson()) },
      });
      return;
    }

    if (type === "export") {
      const kind = data.kind;
      if (kind === "glb") {
        const bytes = session.exportGlb(Boolean(data.includeAvatar));
        self.postMessage({ id, ok: true, result: { bytes } }, [bytes.buffer]);
      } else if (kind === "obj") {
        self.postMessage({ id, ok: true, result: { text: session.exportObj() } });
      } else if (kind === "svg") {
        self.postMessage({ id, ok: true, result: { text: session.patternSvg() } });
      } else if (kind === "dxf") {
        self.postMessage({ id, ok: true, result: { text: session.exportDxf() } });
      } else if (kind === "json") {
        self.postMessage({ id, ok: true, result: { text: session.templateJson() } });
      } else {
        throw new Error(`Unknown export kind: ${kind}`);
      }
      return;
    }

    throw new Error(`Unknown worker command: ${type}`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
