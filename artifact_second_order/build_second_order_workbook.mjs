import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const builderDir = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(builderDir, "..");
const resultsDir = path.join(projectRoot, "ket_qua_second_order_variation");
const outputDir = path.join(projectRoot, "outputs", "second_order_variation");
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
  return rows.slice(1).filter((r) => r.some((value) => value !== "")).map((values) => {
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

const signature = await readCsv("variation_signature_summary.csv");
const verification = await readCsv("second_order_verification_summary.csv");
const paired = await readCsv("second_order_paired_gain_summary.csv");
const groups = await readCsv("second_order_group_summary.csv");
const tuning = parseCsv(
  await fs.readFile(path.join(resultsDir, "second_order_verification_runs.csv"), "utf8"),
);
const metadata = JSON.parse(await fs.readFile(path.join(resultsDir, "run_metadata.json"), "utf8"));

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Summary");
const signatureSheet = workbook.worksheets.add("Variation signatures");
const verificationSheet = workbook.worksheets.add("Verification");
const pairedSheet = workbook.worksheets.add("Paired gains");
const groupSheet = workbook.worksheets.add("Variation groups");
const protocolSheet = workbook.worksheets.add("Protocol");

const fontFamily = "Arial";
const navy = "#17365D";
const teal = "#0F766E";
const blue = "#2563EB";
const green = "#16A34A";
const amber = "#D97706";
const red = "#DC2626";
const paleGreen = "#E2F0D9";
const paleAmber = "#FFF2CC";
const paleRed = "#FCE8E6";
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
  sheet.getRange(`A1:${endLetter}1`).format.rowHeight = 36;
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(1);
  sheet.showGridLines = false;
  return { headers, endRow, endLetter };
}

const signatureColumns = [
  "descriptor_method", "repeats", "set_size", "test_identities", "descriptor_dimension",
  "auc_mean", "auc_std", "eer_mean", "eer_std", "rank1_accuracy_mean",
  "rank1_accuracy_std", "rank5_accuracy_mean", "mean_reciprocal_rank_mean",
  "genuine_similarity_mean", "impostor_similarity_mean", "mean_ledoit_wolf_shrinkage",
];
const verificationColumns = [
  "method", "enrollment_size", "threshold_mode", "target_far", "test_far_mean",
  "test_far_std", "test_tar_mean", "test_tar_std", "test_eer_mean", "test_eer_std",
  "test_auc_mean", "test_auc_std", "selected_alpha_mean", "selected_fusion_weight_mean",
];
const pairedColumns = [
  "enrollment_size", "threshold_mode", "target_far", "comparison", "variation_group",
  "identities", "mean_frr_reduction", "median_frr_reduction", "ci95_low", "ci95_high",
  "fraction_improved", "fraction_unchanged", "fraction_worsened", "wilcoxon_p_bh",
];
const groupColumns = [
  "variation_group", "method", "enrollment_size", "threshold_mode", "target_far",
  "identities", "variation_score_mean", "genuine_frr_macro_mean",
  "genuine_frr_macro_std", "genuine_tar_micro_mean", "genuine_tar_micro_std",
];
const tuningColumns = [
  "repeat", "enrollment_size", "method", "selected_alpha", "selected_fusion_weight",
  "development_auc", "development_eer", "test_auc", "test_eer",
];

const signatureInfo = writeRecords(signatureSheet, signature, signatureColumns);
const verificationInfo = writeRecords(verificationSheet, verification, verificationColumns);
const pairedInfo = writeRecords(pairedSheet, paired, pairedColumns);
const groupInfo = writeRecords(groupSheet, groups, groupColumns);

for (const [sheet, info] of [
  [signatureSheet, signatureInfo], [verificationSheet, verificationInfo],
  [pairedSheet, pairedInfo], [groupSheet, groupInfo],
]) {
  info.headers.forEach((header, index) => {
    const col = columnLetter(index);
    let width = 17;
    if (header === "descriptor_method" || header === "method") width = 27;
    if (header === "threshold_mode") width = 28;
    if (header === "comparison") width = 54;
    if (header === "variation_group") width = 18;
    sheet.getRange(`${col}:${col}`).format.columnWidth = width;
    if (
      header.includes("far") || header.includes("tar") || header.includes("frr") ||
      header.includes("auc") || header.includes("eer") || header.includes("accuracy") ||
      header.includes("similarity") || header.includes("fraction") ||
      header.startsWith("ci95") || header.includes("shrinkage")
    ) {
      sheet.getRange(`${col}2:${col}${info.endRow}`).format.numberFormat = "0.0000";
    }
    if (header.includes("p_bh")) {
      sheet.getRange(`${col}2:${col}${info.endRow}`).format.numberFormat = "0.00E+00";
    }
  });
}

for (const [sheet, info] of [[pairedSheet, pairedInfo], [groupSheet, groupInfo]]) {
  const index = info.headers.indexOf("variation_group");
  const col = columnLetter(index);
  const range = sheet.getRange(`${col}2:${col}${info.endRow}`);
  range.conditionalFormats.add("containsText", { text: "low", format: { fill: paleGreen, font: { color: green, bold: true } } });
  range.conditionalFormats.add("containsText", { text: "medium", format: { fill: paleAmber, font: { color: amber, bold: true } } });
  range.conditionalFormats.add("containsText", { text: "high", format: { fill: paleRed, font: { color: red, bold: true } } });
}

summary.showGridLines = false;
summary.getRange("A2:P2").format.borders = { bottom: { style: "medium", color: navy } };
summary.getRange("A2").values = [["Second-order intra-personal variation analysis"]];
summary.getRange("A2").format.font = { name: fontFamily, size: 16, bold: true, color: "#1F2937" };
summary.getRange("A3").values = [["Covariance identity signal and verification utility on cleaned_795"]];
summary.getRange("A3").format.font = { name: fontFamily, size: 10, italic: true, color: "#64748B" };

summary.getRange("A5:B10").values = [
  ["Development / test identities", "243 / 552"],
  ["Covariance signature sets", "25 + 25 disjoint images per identity"],
  ["Verification repeats", metadata.config.repeats],
  ["PCA-whitened dimensions", metadata.transform.dimension],
  ["Within-class variance retained", metadata.transform.explained_within_variation_ratio],
  ["Primary target FAR", 0.001],
];
summary.getRange("A5:A10").format = { fill: "#D9EAF7", font: { name: fontFamily, bold: true, color: navy } };
summary.getRange("A5:B10").format.borders = { insideHorizontal: { style: "thin", color: border } };
summary.getRange("B9:B10").format.numberFormat = "0.00%";

const signatureOrder = ["sample_covariance", "ledoit_wolf_covariance", "diagonal_variance"];
summary.getRange("A13:G13").values = [["Covariance descriptor", "AUC", "EER", "Rank-1", "Rank-5", "Chance Rank-1", "Rank-1 / chance"]];
summary.getRange("A14:E16").writeValues(signatureOrder.map((method) => {
  const row = signature.find((item) => item.descriptor_method === method);
  return [method, row.auc_mean, row.eer_mean, row.rank1_accuracy_mean, row.rank5_accuracy_mean];
}));
summary.getRange("F14:F16").formulas = [["=1/552"], ["=1/552"], ["=1/552"]];
summary.getRange("G14:G16").formulas = [["=D14/F14"], ["=D15/F15"], ["=D16/F16"]];
summary.getRange("A13:G16").format.borders = { insideHorizontal: { style: "thin", color: border } };
summary.getRange("A13:G13").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("B14:F16").format.numberFormat = "0.00%";
summary.getRange("G14:G16").format.numberFormat = "0.0x";

const methodOrder = ["centroid_cosine", "centroid_plus_global", "centroid_plus_personal", "global_mahalanobis", "personal_shrinkage"];
const operationalRows = verification.filter((row) => row.enrollment_size === 10 && row.target_far === 0.001 && row.threshold_mode === "development_threshold");
const matchedRows = verification.filter((row) => row.enrollment_size === 10 && row.target_far === 0.001 && row.threshold_mode === "test_far_matched_diagnostic");
summary.getRange("A20:G20").values = [["Method", "Operational FAR", "Operational TAR", "FAR drift", "Matched-FAR TAR", "TAR gain vs centroid", "EER"]];
summary.getRange("A21:C25").writeValues(methodOrder.map((method) => {
  const row = operationalRows.find((item) => item.method === method);
  return [method, row.test_far_mean, row.test_tar_mean];
}));
summary.getRange("D21:D25").formulas = [["=B21-$B$10"], ["=B22-$B$10"], ["=B23-$B$10"], ["=B24-$B$10"], ["=B25-$B$10"]];
summary.getRange("E21:E25").writeValues(methodOrder.map((method) => [matchedRows.find((item) => item.method === method).test_tar_mean]));
summary.getRange("F21:F25").formulas = [["=E21-$E$21"], ["=E22-$E$21"], ["=E23-$E$21"], ["=E24-$E$21"], ["=E25-$E$21"]];
summary.getRange("G21:G25").writeValues(methodOrder.map((method) => [matchedRows.find((item) => item.method === method).test_eer_mean]));
summary.getRange("A20:G25").format.borders = { insideHorizontal: { style: "thin", color: border } };
summary.getRange("A20:G20").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("B21:G25").format.numberFormat = "0.000%";
summary.getRange("D22:D25").conditionalFormats.add("cellIs", { operator: "greaterThan", formula: 0, format: { fill: paleRed, font: { color: red, bold: true } } });

const matchedPersonalVsCentroid = paired.filter((row) =>
  row.enrollment_size === 10 && row.target_far === 0.001 &&
  row.threshold_mode === "test_far_matched_diagnostic" &&
  row.comparison === "centroid_plus_personal_vs_centroid_cosine"
);
const matchedPersonalVsGlobal = paired.find((row) =>
  row.enrollment_size === 10 && row.target_far === 0.001 &&
  row.threshold_mode === "test_far_matched_diagnostic" && row.variation_group === "all" &&
  row.comparison === "centroid_plus_personal_vs_centroid_plus_global"
);
summary.getRange("A29:G29").values = [["Variation group", "Identities", "FRR reduction", "CI low", "CI high", "Improved", "BH-adjusted p"]];
const groupOrder = ["all", "low", "medium", "high"];
summary.getRange("A30:G33").writeValues(groupOrder.map((group) => {
  const row = matchedPersonalVsCentroid.find((item) => item.variation_group === group);
  return [group, row.identities, row.mean_frr_reduction, row.ci95_low, row.ci95_high, row.fraction_improved, row.wilcoxon_p_bh];
}));
summary.getRange("A29:G33").format.borders = { insideHorizontal: { style: "thin", color: border } };
summary.getRange("A29:G29").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("C30:F33").format.numberFormat = "0.000%";
summary.getRange("G30:G33").format.numberFormat = "0.00E+00";
summary.getRange("A31").format.fill = paleGreen;
summary.getRange("A32").format.fill = paleAmber;
summary.getRange("A33").format.fill = paleRed;

summary.getRange("A37:F41").values = [
  ["Finding", "Covariance-only sample descriptors identify the matching identity at rank 1 in 71.78% of tests; chance is 0.18%.", "", "", "", ""],
  ["Verification effect", "At matched FAR, centroid + personal covariance improves FRR by only 0.0229 percentage points versus centroid.", "", "", "", ""],
  ["Personal vs global", `Personal covariance minus global covariance: ${(matchedPersonalVsGlobal.mean_frr_reduction * 100).toFixed(4)} percentage points; 95% CI crosses zero.`, "", "", "", ""],
  ["Operational warning", "Development-derived fused thresholds drift above the target FAR on test, so the apparent operational TAR gain is partly a FAR tradeoff.", "", "", "", ""],
  ["Decision", "Keep centroid enrollment as the practical method. Treat covariance as evidence of identity-specific structure and a motivation for Project II.", "", "", "", ""],
];
for (let row = 37; row <= 41; row += 1) summary.mergeCells(`B${row}:F${row}`);
summary.getRange("A37:A41").format.font = { name: fontFamily, bold: true, color: navy };
summary.getRange("B37:F41").format.wrapText = true;

summary.getRange("A2:P41").format.font.name = fontFamily;
summary.getRange("A:A").format.columnWidth = 27;
summary.getRange("B:B").format.columnWidth = 27;
summary.getRange("C:G").format.columnWidth = 19;
summary.getRange("A37:F41").format.rowHeight = 34;

const signatureChart = summary.charts.add("bar", summary.getRange("A13:B16"));
signatureChart.title = "Covariance-only AUC";
signatureChart.titleTextStyle.typeface = fontFamily;
signatureChart.hasLegend = false;
signatureChart.xAxis = { axisType: "textAxis", textStyle: { typeface: fontFamily } };
signatureChart.yAxis = { numberFormatCode: "0%", numberFormatSourceLinked: false, textStyle: { typeface: fontFamily } };
signatureChart.setPosition("I4", "P17");

const tarChart = summary.charts.add("bar", [
  summary.getRange("A20:A25"),
  summary.getRange("E20:E25"),
]);
tarChart.title = "Matched-FAR TAR at K=10";
tarChart.titleTextStyle.typeface = fontFamily;
tarChart.hasLegend = false;
tarChart.xAxis = { axisType: "textAxis", textStyle: { typeface: fontFamily } };
tarChart.yAxis = { numberFormatCode: "0.0%", numberFormatSourceLinked: false, textStyle: { typeface: fontFamily } };
tarChart.setPosition("I19", "P34");

const protocolRows = [
  ["Parameter", "Value"],
  ["Cohort", "cleaned_795"],
  ["Development identities", 243],
  ["Test identities", 552],
  ["Embedding model", "ArcFace pretrained embedding, 512 dimensions"],
  ["PCA source", "Within-identity residuals from development identities only"],
  ["PCA dimensions", metadata.transform.dimension],
  ["Within-class variance retained", metadata.transform.explained_within_variation_ratio],
  ["Signature split", "Two disjoint sets of 25 images per identity"],
  ["Enrollment sizes", metadata.config.enrollment_sizes.join(", ")],
  ["Target FARs", metadata.config.target_fars.join(", ")],
  ["Repeats", metadata.config.repeats],
  ["Shrinkage grid", metadata.config.shrinkage_grid.join(", ")],
  ["Fusion grid", metadata.config.fusion_grid.join(", ")],
  ["Hyperparameter selection", "Development TAR at FAR 0.001"],
  ["Operational threshold", "Development impostor scores only"],
  ["Matched-FAR diagnostic", "Test threshold used only for post-hoc discrimination comparison"],
  ["Embedding SHA-256", metadata.inputs.embeddings_sha256],
  ["Interpretation limit", "Covariance can include identity-correlated acquisition and image-quality effects"],
];
protocolSheet.getRange("A1:B19").writeValues(protocolRows);
protocolSheet.getRange("A1:B19").format.font = { name: fontFamily, size: 10, color: "#1F2937" };
protocolSheet.getRange("A1:B1").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" } };
protocolSheet.getRange("A1:B19").format.borders = { insideHorizontal: { style: "thin", color: border } };
protocolSheet.getRange("A:A").format.columnWidth = 38;
protocolSheet.getRange("B:B").format.columnWidth = 84;
protocolSheet.getRange("B2:B19").format.wrapText = true;
protocolSheet.getRange("B8").format.numberFormat = "0.00%";
protocolSheet.freezePanes.freezeRows(1);
protocolSheet.showGridLines = false;

summary.tabColor = navy;
signatureSheet.tabColor = teal;
verificationSheet.tabColor = blue;
pairedSheet.tabColor = red;
groupSheet.tabColor = amber;
protocolSheet.tabColor = "#A5A5A5";

workbook.recalculate();
await fs.mkdir(previewDir, { recursive: true });
const summaryCheck = await workbook.inspect({
  kind: "table", range: "Summary!A2:G41", include: "values,formulas",
  tableMaxRows: 45, tableMaxCols: 8,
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
  ["Summary", "A1:P41"],
  ["Variation signatures", `A1:${signatureInfo.endLetter}${signatureInfo.endRow}`],
  ["Verification", "A1:N30"],
  ["Paired gains", "A1:N35"],
  ["Variation groups", "A1:K35"],
  ["Protocol", "A1:B19"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1.2, format: "png" });
  await fs.writeFile(path.join(previewDir, `${sheetName.replaceAll(" ", "_")}.png`), new Uint8Array(await preview.arrayBuffer()));
}

await fs.mkdir(outputDir, { recursive: true });
const outputPath = path.join(outputDir, "second_order_variation_analysis.xlsx");
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(outputPath);
const savedWorkbook = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
const savedCheck = await savedWorkbook.inspect({ kind: "sheet,table", maxChars: 6000, tableMaxRows: 5, tableMaxCols: 8 });
console.log(savedCheck.ndjson);
console.log(`Saved workbook to ${outputPath}`);
