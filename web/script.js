const $ = (id) => document.getElementById(id);
const percent = (p) => (p < 0.01 ? "under 1%" : p > 0.99 ? "over 99%" : `${Math.round(p * 100)}%`);

const VERDICTS = { fake: "Likely manipulated", real: "No sign of manipulation found", unsure: "Unsure", no_face: "No face found" };
const NOTES = {
  image: "",
  heatmap: "Bright areas pushed the image branch towards “fake” (Grad-CAM). They show what the model used, not where an edit was made.",
  graph: "Each dot is one image patch. Lines join it to the 9 patches the model found most similar.",
};
let faces = [];
let latest = 0;

function count(n, noun) {
  return `${n} ${noun}${n === 1 ? "" : "s"}`;
}

function explain(r) {
  if (r.verdict === "no_face") {
    return r.kind === "video"
      ? `No face was found in the ${count(r.frames, "frame")} checked, so there is nothing to score.`
      : "The model only judges faces. Try a picture where a face is larger or turned to the camera.";
  }
  if (r.kind === "video") {
    return `Estimated chance of being fake: ${percent(r.fake)}, averaged over ${count(r.faces.length, "face")} in ${count(r.frames, "frame")} spread across the video.`;
  }
  const several = r.faces.length > 1 ? ` This is the highest of ${r.faces.length} faces.` : "";
  return `Estimated chance of being fake: ${percent(r.fake)}.${several}`;
}

function graph({ side, edges }) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const cell = 100 / side;
  const at = (i) => [((i % side) + 0.5) * cell, (Math.floor(i / side) + 0.5) * cell];
  svg.setAttribute("viewBox", "0 0 100 100");
  for (const [a, b] of edges) {
    const line = document.createElementNS(ns, "line");
    const [[x1, y1], [x2, y2]] = [at(a), at(b)];
    for (const [k, v] of Object.entries({ x1, y1, x2, y2 })) line.setAttribute(k, v);
    svg.append(line);
  }
  for (let i = 0; i < side * side; i++) {
    const dot = document.createElementNS(ns, "circle");
    const [cx, cy] = at(i);
    for (const [k, v] of Object.entries({ cx, cy, r: 1.1 })) dot.setAttribute(k, v);
    svg.append(dot);
  }
  return svg;
}

function drawFaces(view) {
  $("view-note").textContent = faces.length ? NOTES[view] : "";
  for (const b of $("views").children) b.setAttribute("aria-pressed", b.dataset.view === view);
  $("faces").replaceChildren(
    ...faces.map((face, i) => {
      const item = document.createElement("li");
      const picture = document.createElement("div");
      picture.className = "picture";
      const img = document.createElement("img");
      img.src = view === "heatmap" ? face.heatmap : face.image;
      img.alt = `Face ${i + 1}`;
      picture.append(img);
      if (view === "graph") picture.append(graph(face.graph));
      const caption = document.createElement("div");
      caption.className = "caption";
      caption.textContent = `Fake: ${percent(face.fake)}`;
      const small = document.createElement("small");
      small.textContent = face.seconds === undefined ? `Face ${i + 1}` : `at ${face.seconds.toFixed(1)} s`;
      caption.append(small);
      item.append(picture, caption);
      return item;
    }),
  );
}

function show(r, unsure) {
  faces = r.faces;
  $("verdict").textContent = VERDICTS[r.verdict];
  $("explain").textContent = explain(r);
  $("scale").hidden = r.fake === null;
  if (r.fake !== null) {
    $("marker").style.left = `${r.fake * 100}%`;
    $("band").style.left = `${unsure[0] * 100}%`;
    $("band").style.width = `${(unsure[1] - unsure[0]) * 100}%`;
  }
  const has = (key) => faces.length > 0 && faces.every((f) => f[key]);
  for (const b of $("views").children) b.hidden = !has(b.dataset.view);
  $("views").hidden = !has("heatmap") && !has("graph");
  drawFaces("image");
  $("result").hidden = false;
}

async function analyse(file) {
  const turn = ++latest; // a slower earlier upload must not overwrite a newer one
  $("result").hidden = true;
  $("status").textContent = `Analysing ${file.name}…`;
  try {
    const { unsure, max_mb } = await info;
    if (file.size > max_mb * 1024 * 1024) throw new Error(`The file is larger than ${max_mb} MB.`);
    const body = new FormData();
    body.append("file", file);
    const response = await fetch("/api/detect", { method: "POST", body });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The server could not analyse this file.");
    if (turn !== latest) return;
    $("status").textContent = file.name;
    show(data, unsure);
  } catch (error) {
    if (turn !== latest) return;
    $("status").textContent = error instanceof TypeError ? "Could not reach the server. Is it still running?" : error.message;
  }
}

const info = fetch("/api/info").then((r) => r.json());
info.catch(() => ($("status").textContent = "Could not reach the server. Is it still running?"));

$("file").addEventListener("change", (e) => {
  if (e.target.files[0]) analyse(e.target.files[0]);
  e.target.value = ""; // so that the same file can be chosen again
});
$("views").addEventListener("click", (e) => e.target.dataset.view && drawFaces(e.target.dataset.view));
for (const type of ["dragenter", "dragover"]) $("drop").addEventListener(type, (e) => (e.preventDefault(), $("drop").classList.add("over")));
for (const type of ["dragleave", "drop"]) $("drop").addEventListener(type, (e) => (e.preventDefault(), $("drop").classList.remove("over")));
$("drop").addEventListener("drop", (e) => e.dataTransfer.files[0] && analyse(e.dataTransfer.files[0]));
