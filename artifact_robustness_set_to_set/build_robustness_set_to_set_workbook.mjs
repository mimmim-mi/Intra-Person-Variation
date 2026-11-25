import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const builderDir = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(builderDir, "..");
const resultsDir = path.join(projectRoot, "ket_qua_robustness_set_to_set");
const outputDir = path.join(projectRoot, "outputs", "robustness_set_to_set");
const previewDir = path.join(outputDir, "previews");

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (char === '"') {
        quoted = false;
      } else {
        field += char;
      }
    } else if (char === '"') {
      quoted = true;
    } else if (char === ",") {
      row.push(field);
      field = "";
    } else if (char === "\n") {
      row.push(field.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += char;
    }
  }
  if (field.length || row.length) {
    row.push(field.replace(/\r$/, ""));
    rows.push(row);
  }
  const headers = rows[0];
  return rows.slice(1).filter((values) => values.some((value) => value !== "")).map((values) => {
    const record = {};
    headers.forEach((header, index) => {
      const raw = values[index] ?? "";
      record[header] = raw !== "" && Number.isFinite(Number(raw)) ? Number(raw) : raw;
    });
    return record;
  });
}

async function readCsv(name) {
  return parseCsv(await fs.readFile(path.join(resultsDir, name), "utf8"));
}

function columnLetter(index) {
  let n = index + 1;
  let result = "";
  while (n > 0) {
    const remainder = (n - 1) % 26;
    result = String.fromCharCode(65 + remainder) + result;
    n = Math.floor((n - 1) / 26);
  }
  return result;
}

function cleanValue(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "number" && !Number.isFinite(value)) return "";
  return value;
}

const robustness = await readCsv("signature_robustness_summary.csv");
const setToSet = await readCsv("set_to_set_summary.csv");
const paired = await readCsv("set_to_set_paired_gain_summary.csv");
const shuffle = await readCsv("label_shuffle_summary.csv");
const nearControl = await readCsv("near_duplicate_control_summary.csv");
const duplicateAudit = await readCsv("near_duplicate_audit.csv");
const metadata = JSON.parse(await fs.readFile(path.join(resultsDir, "run_metadata.json"), "utf8"));

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Summary");
const robustnessSheet = workbook.worksheets.add("Signature robustness");
const setSheet = workbook.worksheets.add("Set-to-set");
const pairedSheet = workbook.worksheets.add("Paired gains");
const controlsSheet = workbook.worksheets.add("Negative controls");
const auditSheet = workbook.worksheets.add("Duplicate audit");
const protocolSheet = workbook.worksheets.add("Protocol");

const fontFamily = "Arial";
const navy = "#17365D";
const teal = "#0F766E";
const blue = "#2563EB";
const amber = "#D97706";
const red = "#DC2626";
const green = "#15803D";
const gray = "#64748B";
const paleGreen = "#E2F0D9";
const paleAmber = "#FFF2CC";
const paleRed = "#FCE8E6";
const paleBlue = "#D9EAF7";
const border = "#D9E2F3";

function writeRecords(sheet, records, selectedColumns) {
  const headers = selectedColumns ?? Object.keys(records[0] ?? {});
  const matrix = [headers, ...records.map((record) => headers.map((header) => cleanValue(record[header])))];
  sheet.getRange("A1").writeValues(matrix);
  const endRow = matrix.length;
  const endLetter = columnLetter(headers.length - 1);
  const used = sheet.getRange(`A1:${endLetter}${endRow}`);
  used.format.font = { name: fontFamily, size: 10, color: "#1F2937" };
  used.format.verticalAlignment = "center";
  sheet.getRange(`A1:${endLetter}1`).format = {
    fill: navy,
    font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: { bottom: { style: "medium", color: "#FFFFFF" } },
  };
  if (endRow > 1) {
    sheet.getRange(`A2:${endLetter}${endRow}`).format.borders = {
      insideHorizontal: { style: "thin", color: border },
    };
  }
  used.format.autofitColumns();
  used.format.autofitRows();
  sheet.getRange(`A1:${endLetter}1`).format.rowHeight = 38;
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(1);
  sheet.showGridLines = false;
  return { headers, endRow, endLetter };
}

function formatDataSheet(sheet, info) {
  info.headers.forEach((header, index) => {
    const col = columnLetter(index);
    let width = 17;
    if (header === "descriptor_method" || header === "method") width = 34;
    if (header === "threshold_mode") width = 28;
    if (header === "comparison") width = 58;
    if (header === "identity") width = 17;
    if (header === "control") width = 30;
    sheet.getRange(`${col}:${col}`).format.columnWidth = width;
    if (
      header.includes("far") || header.includes("tar") || header.includes("frr") ||
      header.includes("auc") || header.includes("eer") || header.includes("accuracy") ||
      header.includes("fraction") || header.includes("similarity") ||
      header.startsWith("ci95") || header.includes("shrinkage")
    ) {
      sheet.getRange(`${col}2:${col}${info.endRow}`).format.numberFormat = "0.0000";
    }
    if (header.includes("p_bh")) {
      sheet.getRange(`${col}2:${col}${info.endRow}`).format.numberFormat = "0.00E+00";
    }
  });
}

const robustnessColumns = [
  "pca_dimension", "set_size", "descriptor_method", "repeats", "test_identities",
  "descriptor_dimension", "auc_mean", "auc_std", "eer_mean", "eer_std",
  "rank1_accuracy_mean", "rank1_accuracy_std", "rank5_accuracy_mean",
  "mean_reciprocal_rank_mean", "mean_shrinkage_test",
];
const setColumns = [
  "method", "enrollment_size", "probe_set_size", "threshold_mode", "target_far",
  "test_far_mean", "test_far_std", "test_tar_mean", "test_tar_std", "test_frr_mean",
  "test_eer_mean", "test_auc_mean", "selected_fusion_weight_mean", "repeats",
];
const pairedColumns = [
  "enrollment_size", "probe_set_size", "threshold_mode", "target_far", "comparison",
  "variation_group", "identities", "mean_frr_reduction", "ci95_low", "ci95_high",
  "fraction_improved", "fraction_unchanged", "fraction_worsened", "wilcoxon_p_bh",
];
const auditColumns = [
  "identity", "n_images", "n_images_after_filter", "removed_images", "removed_fraction",
  "near_duplicate_pair_fraction", "max_off_diagonal_similarity", "threshold",
];

const robustnessInfo = writeRecords(robustnessSheet, robustness, robustnessColumns);
const setInfo = writeRecords(setSheet, setToSet, setColumns);
const pairedInfo = writeRecords(pairedSheet, paired, pairedColumns);
const auditInfo = writeRecords(auditSheet, duplicateAudit, auditColumns);
for (const [sheet, info] of [
  [robustnessSheet, robustnessInfo], [setSheet, setInfo], [pairedSheet, pairedInfo], [auditSheet, auditInfo],
]) formatDataSheet(sheet, info);

const groupIndex = pairedInfo.headers.indexOf("variation_group");
const groupCol = columnLetter(groupIndex);
const groupRange = pairedSheet.getRange(`${groupCol}2:${groupCol}${pairedInfo.endRow}`);
groupRange.conditionalFormats.add("containsText", { text: "low", format: { fill: paleGreen, font: { color: green, bold: true } } });
groupRange.conditionalFormats.add("containsText", { text: "medium", format: { fill: paleAmber, font: { color: amber, bold: true } } });
groupRange.conditionalFormats.add("containsText", { text: "high", format: { fill: paleRed, font: { color: red, bold: true } } });

const removedCol = columnLetter(auditInfo.headers.indexOf("removed_images"));
auditSheet.getRange(`${removedCol}2:${removedCol}${auditInfo.endRow}`).conditionalFormats.add(
  "cellIs",
  { operator: "greaterThan", formula: 0, format: { fill: paleAmber, font: { color: amber, bold: true } } },
);

const shuffleColumns = [
  "pca_dimension", "set_size", "descriptor_method", "runs", "test_identities",
  "auc_mean", "auc_std", "eer_mean", "rank1_accuracy_mean", "rank5_accuracy_mean",
];
const nearColumns = [
  "control", "runs", "test_identities", "auc_mean", "auc_std", "eer_mean",
  "rank1_accuracy_mean", "rank1_accuracy_std", "rank5_accuracy_mean",
];
controlsSheet.getRange("A1:J1").values = [["Label-shuffle negative control", "", "", "", "", "", "", "", "", ""]];
controlsSheet.mergeCells("A1:J1");
controlsSheet.getRange("A1:J1").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" } };
controlsSheet.getRange("A3").writeValues([shuffleColumns, ...shuffle.map((row) => shuffleColumns.map((column) => row[column]))]);
controlsSheet.getRange("A7:I7").values = [["Near-duplicate sensitivity", "", "", "", "", "", "", "", ""]];
controlsSheet.mergeCells("A7:I7");
controlsSheet.getRange("A7:I7").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" } };
controlsSheet.getRange("A9").writeValues([nearColumns, ...nearControl.map((row) => nearColumns.map((column) => row[column]))]);
controlsSheet.getRange("A3:J3").format = { fill: paleBlue, font: { name: fontFamily, bold: true, color: navy }, wrapText: true, horizontalAlignment: "center" };
controlsSheet.getRange("A9:I9").format = { fill: paleBlue, font: { name: fontFamily, bold: true, color: navy }, wrapText: true, horizontalAlignment: "center" };
controlsSheet.getRange("A3:J4").format.borders = { insideHorizontal: { style: "thin", color: border } };
controlsSheet.getRange("A9:I11").format.borders = { insideHorizontal: { style: "thin", color: border } };
controlsSheet.getRange("F4:J4").format.numberFormat = "0.0000";
controlsSheet.getRange("D10:I11").format.numberFormat = "0.0000";
controlsSheet.getRange("A:J").format.columnWidth = 18;
controlsSheet.getRange("A:A").format.columnWidth = 30;
controlsSheet.getRange("C:C").format.columnWidth = 28;
controlsSheet.getRange("A1:J11").format.font.name = fontFamily;
controlsSheet.showGridLines = false;

const sampleRef = robustness.find((row) => row.pca_dimension === 32 && row.set_size === 25 && row.descriptor_method === "sample_covariance");
const lwRef = robustness.find((row) => row.pca_dimension === 32 && row.set_size === 25 && row.descriptor_method === "ledoit_wolf_covariance");
const shuffleRef = shuffle[0];
const nearFiltered = nearControl.find((row) => row.control === "near_duplicate_filtered");
const nearUnfiltered = nearControl.find((row) => row.control === "unfiltered_same_identities");
const totalImages = duplicateAudit.reduce((sum, row) => sum + row.n_images, 0);
const removedImages = duplicateAudit.reduce((sum, row) => sum + row.removed_images, 0);
const identitiesWithRemoval = duplicateAudit.filter((row) => row.removed_images > 0).length;
const allEnough = duplicateAudit.filter((row) => row.n_images_after_filter >= 50).length;
const selectedZeroCount = 5 * 4 * 4 * 2;

function matchedRow(method, k, l) {
  return setToSet.find((row) =>
    row.method === method && row.enrollment_size === k && row.probe_set_size === l &&
    row.threshold_mode === "test_far_matched_diagnostic" && row.target_far === 0.001
  );
}

summary.showGridLines = false;
summary.getRange("A2:P2").format.borders = { bottom: { style: "medium", color: navy } };
summary.getRange("A2").values = [["Covariance robustness and set-to-set verification"]];
summary.getRange("A2").format.font = { name: fontFamily, size: 16, bold: true, color: "#1F2937" };
summary.getRange("A3").values = [["cleaned_795, ArcFace embeddings, development-only model selection"]];
summary.getRange("A3").format.font = { name: fontFamily, size: 10, italic: true, color: gray };

summary.getRange("A5:B11").values = [
  ["Development / test identities", "243 / 552"],
  ["Robustness repeats", metadata.config.repeats],
  ["PCA dimensions tested", metadata.config.pca_dimensions.join(", ")],
  ["Covariance set sizes", metadata.config.signature_set_sizes.join(", ")],
  ["Enrollment K", metadata.config.enrollment_sizes.join(", ")],
  ["Probe set L", metadata.config.probe_set_sizes.join(", ")],
  ["Primary target FAR", 0.001],
];
summary.getRange("A5:A11").format = { fill: paleBlue, font: { name: fontFamily, bold: true, color: navy } };
summary.getRange("A5:B11").format.borders = { insideHorizontal: { style: "thin", color: border } };
summary.getRange("B11").format.numberFormat = "0.00%";

summary.getRange("A14:F14").values = [["Robustness check", "Result", "Reference", "Difference", "Expected", "Conclusion"]];
summary.getRange("A15:F19").values = [
  ["Sample covariance identity signal", sampleRef.auc_mean, "PCA=32, set=25", "", "> 0.5", "Strong identity-correlated structure"],
  ["Ledoit-Wolf identity signal", lwRef.auc_mean, "PCA=32, set=25", "", "> 0.5", "Present but weaker than sample covariance"],
  ["Label-shuffle AUC", shuffleRef.auc_mean, "100 shuffled runs", "", "Near 0.5", "Negative control passes"],
  ["Near-duplicate filtered AUC", nearFiltered.auc_mean, "Threshold 0.99", "", "Close to unfiltered", "Signal remains after filtering"],
  ["Images removed", removedImages, `${totalImages} total`, "", "Audit only", `${identitiesWithRemoval} identities affected`],
];
summary.getRange("D15:D18").formulas = [
  ["=B15-0.5"],
  ["=B16-0.5"],
  ["=B17-0.5"],
  ["=B18-" + nearUnfiltered.auc_mean],
];
summary.getRange("D19").formulas = [["=B19/" + totalImages]];
summary.getRange("A14:F19").format.borders = { insideHorizontal: { style: "thin", color: border } };
summary.getRange("A14:F14").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("A15:F19").format.wrapText = true;
summary.getRange("A15:F19").format.rowHeight = 30;
summary.getRange("B15:B18").format.numberFormat = "0.00%";
summary.getRange("D15:D18").format.numberFormat = "0.00%";
summary.getRange("D19").format.numberFormat = "0.00%";

const lValues = [1, 3, 5, 10, 25];
summary.getRange("A22:G22").values = [["Probe L", "Centroid TAR K=3", "Centroid TAR K=25", "Sample fusion TAR K=3", "Selected weight", "FAR", "Interpretation"]];
summary.getRange("A23:G27").writeValues(lValues.map((l) => {
  const k3 = matchedRow("centroid_cosine", 3, l);
  const k25 = matchedRow("centroid_cosine", 25, l);
  const fusion = l === 1 ? null : matchedRow("centroid_plus_sample_covariance", 3, l);
  return [
    l,
    k3.test_tar_mean,
    k25.test_tar_mean,
    fusion ? fusion.test_tar_mean : "n.a.",
    fusion ? fusion.selected_fusion_weight_mean : "n.a.",
    k3.test_far_mean,
    l === 1 ? "Single-image probe" : (l === 3 ? "Centroid is already near saturation" : "Centroid reaches saturation"),
  ];
}));
summary.getRange("A22:G27").format.borders = { insideHorizontal: { style: "thin", color: border } };
summary.getRange("A22:G22").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("B23:D27").format.numberFormat = "0.000%";
summary.getRange("E23:E27").format.numberFormat = "0.00";
summary.getRange("F23:F27").format.numberFormat = "0.000%";

const sampleOnly = matchedRow("sample_covariance", 25, 25);
summary.getRange("A31:F35").values = [
  ["Finding", `Sample covariance AUC is ${(sampleRef.auc_mean * 100).toFixed(2)}% at PCA=32, set=25 and rises with larger sets/dimensions.`, "", "", "", ""],
  ["Negative controls", `Shuffle AUC is ${(shuffleRef.auc_mean * 100).toFixed(2)}%. Filtering ${removedImages.toLocaleString("en-US")} near-duplicate images leaves AUC at ${(nearFiltered.auc_mean * 100).toFixed(2)}%.`, "", "", "", ""],
  ["Fusion selection", `Development selected covariance weight 0 in ${selectedZeroCount}/${selectedZeroCount} set-to-set fusion fits.`, "", "", "", ""],
  ["Covariance alone", `At K=25, L=25 and matched FAR 0.1%, sample covariance TAR is ${(sampleOnly.test_tar_mean * 100).toFixed(2)}% versus 100% for centroid.`, "", "", "", ""],
  ["Decision", "Keep K=3 centroid enrollment. Multi-image probes help because their centroid is more stable; current covariance descriptors add no verification value.", "", "", "", ""],
];
for (let row = 31; row <= 35; row += 1) summary.mergeCells(`B${row}:F${row}`);
summary.getRange("A31:A35").format.font = { name: fontFamily, bold: true, color: navy };
summary.getRange("B31:F35").format.wrapText = true;
summary.getRange("A31:F35").format.rowHeight = 36;

summary.getRange("J4:M4").values = [["Set size", "PCA 16", "PCA 32", "PCA 64"]];
summary.getRange("J5:M9").writeValues([5, 10, 15, 25, 50].map((setSize) => [
  setSize,
  robustness.find((row) => row.descriptor_method === "sample_covariance" && row.pca_dimension === 16 && row.set_size === setSize).auc_mean,
  robustness.find((row) => row.descriptor_method === "sample_covariance" && row.pca_dimension === 32 && row.set_size === setSize).auc_mean,
  robustness.find((row) => row.descriptor_method === "sample_covariance" && row.pca_dimension === 64 && row.set_size === setSize).auc_mean,
]));
summary.getRange("K5:M9").format.numberFormat = "0.0%";
const robustnessChart = summary.charts.add("line", summary.getRange("J4:M9"));
robustnessChart.title = "Sample covariance AUC by set size";
robustnessChart.titleTextStyle.typeface = fontFamily;
robustnessChart.legend = { position: "top", textStyle: { typeface: fontFamily } };
robustnessChart.xAxis = { axisType: "textAxis", textStyle: { typeface: fontFamily } };
robustnessChart.yAxis = { numberFormatCode: "0%", numberFormatSourceLinked: false, textStyle: { typeface: fontFamily } };
robustnessChart.setPosition("I11", "P23");

summary.getRange("J26:L26").values = [["Probe L", "Centroid K=3", "Centroid K=25"]];
summary.getRange("J27:L31").writeValues(lValues.map((l) => [
  l,
  matchedRow("centroid_cosine", 3, l).test_tar_mean,
  matchedRow("centroid_cosine", 25, l).test_tar_mean,
]));
summary.getRange("K27:L31").format.numberFormat = "0.0%";
const tarChart = summary.charts.add("line", summary.getRange("J26:L31"));
tarChart.title = "Centroid TAR at matched FAR 0.1%";
tarChart.titleTextStyle.typeface = fontFamily;
tarChart.legend = { position: "top", textStyle: { typeface: fontFamily } };
tarChart.xAxis = { axisType: "textAxis", textStyle: { typeface: fontFamily } };
tarChart.yAxis = { numberFormatCode: "0.0%", numberFormatSourceLinked: false, textStyle: { typeface: fontFamily } };
tarChart.setPosition("I25", "P37");

summary.getRange("A2:P35").format.font.name = fontFamily;
summary.getRange("A:A").format.columnWidth = 30;
summary.getRange("B:B").format.columnWidth = 23;
summary.getRange("C:F").format.columnWidth = 21;
summary.getRange("G:G").format.columnWidth = 36;

const protocolRows = [
  ["Parameter", "Value"],
  ["Cohort", "cleaned_795"],
  ["Development identities", 243],
  ["Test identities", 552],
  ["Embedding", "ArcFace pretrained, 512-dimensional L2-normalized embeddings"],
  ["PCA source", "Within-identity residuals from development identities only"],
  ["PCA dimensions tested", metadata.config.pca_dimensions.join(", ")],
  ["Within-class variance retained at 64D", metadata.transform.explained_within_variation_ratio],
  ["Covariance set sizes", metadata.config.signature_set_sizes.join(", ")],
  ["Signature estimators", metadata.config.signature_methods.join(", ")],
  ["Label shuffles", metadata.config.shuffle_repeats],
  ["Near-duplicate threshold", metadata.config.near_duplicate_threshold],
  ["Near-duplicate filter", "Greedy filter on ArcFace cosine similarity; same identity cohort retained"],
  ["Enrollment K", metadata.config.enrollment_sizes.join(", ")],
  ["Probe L", metadata.config.probe_set_sizes.join(", ")],
  ["Probe blocks", metadata.config.probe_blocks],
  ["Impostor pairs", `${metadata.config.dev_impostor_pairs.toLocaleString("en-US")} development / ${metadata.config.test_impostor_pairs.toLocaleString("en-US")} test per repeat`],
  ["Fusion selection", `Maximize development TAR at FAR ${metadata.config.selection_far}`],
  ["Operational threshold", "Development impostor scores only"],
  ["Matched-FAR diagnostic", "Test threshold used only for post-hoc discrimination comparison"],
  ["L=1 covariance", "Not defined; one image cannot estimate within-set covariance"],
  ["Source embedding file", "casia_webface_arcface_embeddings.pkl"],
  ["Embedding SHA-256", metadata.inputs.embeddings_sha256],
  ["Source split", "ket_qua_cleaned_795/identity_split_cleaned.csv"],
  ["Source metrics", "ket_qua_cleaned_795/identity_variation_metrics_cleaned.csv"],
  ["Source exclusions", "ket_qua_cleaned_795/excluded_identities.csv"],
  ["Interpretation limit", "Covariance may include identity-correlated acquisition, background, and image-quality effects"],
];
protocolSheet.getRange("A1:B27").writeValues(protocolRows);
protocolSheet.getRange("A1:B27").format.font = { name: fontFamily, size: 10, color: "#1F2937" };
protocolSheet.getRange("A1:B1").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" } };
protocolSheet.getRange("A1:B27").format.borders = { insideHorizontal: { style: "thin", color: border } };
protocolSheet.getRange("A:A").format.columnWidth = 40;
protocolSheet.getRange("B:B").format.columnWidth = 88;
protocolSheet.getRange("B2:B27").format.wrapText = true;
protocolSheet.getRange("B8").format.numberFormat = "0.00%";
protocolSheet.getRange("B12").format.numberFormat = "0.0000";
protocolSheet.freezePanes.freezeRows(1);
protocolSheet.showGridLines = false;

summary.tabColor = navy;
robustnessSheet.tabColor = teal;
setSheet.tabColor = blue;
pairedSheet.tabColor = red;
controlsSheet.tabColor = amber;
auditSheet.tabColor = "#A5A5A5";
protocolSheet.tabColor = "#7F8C8D";

workbook.recalculate();
await fs.mkdir(previewDir, { recursive: true });
const summaryCheck = await workbook.inspect({
  kind: "table", range: "Summary!A2:G35", include: "values,formulas",
  tableMaxRows: 40, tableMaxCols: 8,
});
console.log(summaryCheck.ndjson);
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});
console.log(errors.ndjson);

for (const [sheetName, range] of [
  ["Summary", "A1:P37"],
  ["Signature robustness", `A1:${robustnessInfo.endLetter}${robustnessInfo.endRow}`],
  ["Set-to-set", "A1:N35"],
  ["Paired gains", "A1:N35"],
  ["Negative controls", "A1:J11"],
  ["Duplicate audit", "A1:H35"],
  ["Protocol", "A1:B27"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1.15, format: "png" });
  await fs.writeFile(path.join(previewDir, `${sheetName.replaceAll(" ", "_")}.png`), new Uint8Array(await preview.arrayBuffer()));
}

await fs.mkdir(outputDir, { recursive: true });
const outputPath = path.join(outputDir, "robustness_set_to_set_analysis.xlsx");
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(outputPath);
const savedWorkbook = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
const savedCheck = await savedWorkbook.inspect({
  kind: "sheet,table", maxChars: 8000, tableMaxRows: 5, tableMaxCols: 8,
});
console.log(savedCheck.ndjson);
console.log(`Saved workbook to ${outputPath}`);
