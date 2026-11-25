import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const builderDir = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(builderDir, "..");
const resultsDir = path.join(projectRoot, "ket_qua_paired_enrollment");
const outputDir = path.join(projectRoot, "outputs", "paired_enrollment_summary");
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
  return rows.slice(1).filter((r) => r.some((v) => v !== "")).map((values) => {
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

const verification = await readCsv("paired_verification_summary.csv");
const gains = await readCsv("paired_frr_gain_summary.csv");
const rescue = await readCsv("probe_transition_summary.csv");
const groups = await readCsv("paired_group_performance.csv");
const comparison = await readCsv("protocol_comparison.csv");
const metadata = JSON.parse(await fs.readFile(path.join(resultsDir, "run_metadata.json"), "utf8"));

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Summary");
const verificationSheet = workbook.worksheets.add("Verification");
const gainSheet = workbook.worksheets.add("Paired FRR gains");
const rescueSheet = workbook.worksheets.add("Probe rescue");
const groupSheet = workbook.worksheets.add("Variation groups");
const comparisonSheet = workbook.worksheets.add("Protocol comparison");
const protocolSheet = workbook.worksheets.add("Protocol");

const fontFamily = "Arial";
const navy = "#17365D";
const teal = "#0F766E";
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
    borders: { preset: "all", style: "thin", color: "#FFFFFF" },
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

const verificationColumns = [
  "enrollment_size", "target_far", "threshold_mean", "threshold_std", "test_far_mean",
  "test_far_std", "test_tar_mean", "test_tar_std", "test_frr_mean", "test_frr_std",
  "test_auc_mean", "test_eer_mean", "test_genuine_mean", "test_impostor_mean",
];
const gainColumns = [
  "target_far", "transition", "variation_group", "identities", "mean_frr_reduction",
  "median_frr_reduction", "ci95_low", "ci95_high", "fraction_improved",
  "fraction_unchanged", "fraction_worsened", "wilcoxon_p_one_sided", "wilcoxon_p_bh",
];
const rescueColumns = [
  "target_far", "transition", "variation_group", "probes", "from_rejected_mean",
  "rescued_mean", "worsened_mean", "rescue_rate_mean", "rescue_rate_std",
  "worsened_rate_mean", "net_reduction_rate_mean",
];
const groupColumns = [
  "variation_group", "enrollment_size", "target_far", "identities", "variation_score_mean",
  "genuine_tar_mean", "genuine_frr_mean", "genuine_frr_std", "sampled_impostor_far_mean",
];
const comparisonColumns = Object.keys(comparison[0] ?? {});

const verificationInfo = writeRecords(verificationSheet, verification, verificationColumns);
const gainInfo = writeRecords(gainSheet, gains, gainColumns);
const rescueInfo = writeRecords(rescueSheet, rescue, rescueColumns);
const groupInfo = writeRecords(groupSheet, groups, groupColumns);
const comparisonInfo = writeRecords(comparisonSheet, comparison, comparisonColumns);

for (const [sheet, info] of [
  [verificationSheet, verificationInfo], [gainSheet, gainInfo], [rescueSheet, rescueInfo],
  [groupSheet, groupInfo], [comparisonSheet, comparisonInfo],
]) {
  info.headers.forEach((header, index) => {
    const col = columnLetter(index);
    let width = 17;
    if (header === "variation_group" || header === "transition") width = 18;
    if (header.includes("protocol")) width = 24;
    sheet.getRange(`${col}:${col}`).format.columnWidth = width;
    if (
      header.includes("far") || header.includes("tar") || header.includes("frr") ||
      header.includes("rate") || header.includes("fraction") || header.includes("threshold") ||
      header.includes("eer") || header.includes("auc") || header.includes("score") ||
      header.startsWith("ci95")
    ) {
      sheet.getRange(`${col}2:${col}${info.endRow}`).format.numberFormat = "0.0000";
    }
  });
}

for (const [sheet, info] of [[gainSheet, gainInfo], [rescueSheet, rescueInfo], [groupSheet, groupInfo]]) {
  const idx = info.headers.indexOf("variation_group");
  const col = columnLetter(idx);
  const range = sheet.getRange(`${col}2:${col}${info.endRow}`);
  range.conditionalFormats.add("containsText", { text: "low", format: { fill: paleGreen, font: { color: green, bold: true } } });
  range.conditionalFormats.add("containsText", { text: "medium", format: { fill: paleAmber, font: { color: amber, bold: true } } });
  range.conditionalFormats.add("containsText", { text: "high", format: { fill: paleRed, font: { color: red, bold: true } } });
}

summary.showGridLines = false;
summary.getRange("A2:P2").format.borders = { bottom: { style: "medium", color: navy } };
summary.getRange("A2").values = [["Paired nested enrollment analysis — cleaned_795"]];
summary.getRange("A2").format.font = { name: fontFamily, size: 16, bold: true, color: "#1F2937" };
summary.getRange("A3").values = [["Common probes, nested templates, shared impostor pairs, development-only thresholds"]];
summary.getRange("A3").format.font = { name: fontFamily, size: 10, italic: true, color: "#64748B" };

summary.getRange("A5:B9").values = [
  ["Cohort", "795 identities retained after excluding 126 suspected label-noise identities"],
  ["Split", "243 development / 552 test identities"],
  ["Common probes", 104639],
  ["Repeats", metadata.config.repeats],
  ["Primary operating point", "Target FAR = 0.001"],
];
summary.getRange("A5:A9").format = { fill: "#D9EAF7", font: { name: fontFamily, bold: true, color: navy } };
summary.getRange("A5:B9").format.borders = { preset: "all", style: "thin", color: border };

const strictVerification = verification.filter((row) => row.target_far === 0.001).sort((a, b) => a.enrollment_size - b.enrollment_size);
summary.getRange("A12:F12").values = [["Enrollment K", "Test TAR", "Test FAR", "EER", "TAR gain vs K=1", "Incremental gain"]];
summary.getRange("A13:D16").writeValues(strictVerification.map((row) => [row.enrollment_size, row.test_tar_mean, row.test_far_mean, row.test_eer_mean]));
summary.getRange("E13").values = [[0]];
summary.getRange("E14:E16").formulas = [["=B14-B13"], ["=B15-B13"], ["=B16-B13"]];
summary.getRange("F13").values = [[0]];
summary.getRange("F14:F16").formulas = [["=B14-B13"], ["=B15-B14"], ["=B16-B15"]];
summary.getRange("A12:F16").format.borders = { preset: "all", style: "thin", color: border };
summary.getRange("A12:F12").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("B13:F16").format.numberFormat = "0.00%";

const strictAllGains = gains.filter((row) => row.target_far === 0.001 && row.variation_group === "all");
const gainOrder = ["K1_to_K3", "K3_to_K5", "K5_to_K10", "K1_to_K10"];
summary.getRange("A20:G20").values = [["Transition", "Mean FRR reduction", "CI low", "CI high", "Improved identities", "Worsened identities", "BH-adjusted p"]];
summary.getRange("A21:G24").writeValues(gainOrder.map((transition) => {
  const row = strictAllGains.find((item) => item.transition === transition);
  return [transition, row.mean_frr_reduction, row.ci95_low, row.ci95_high, row.fraction_improved, row.fraction_worsened, row.wilcoxon_p_bh];
}));
summary.getRange("A20:G24").format.borders = { preset: "all", style: "thin", color: border };
summary.getRange("A20:G20").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("B21:F24").format.numberFormat = "0.00%";
summary.getRange("G21:G24").format.numberFormat = "0.00E+00";

const groupOrder = ["low", "medium", "high"];
const strictK13 = gains.filter((row) => row.target_far === 0.001 && row.transition === "K1_to_K3");
summary.getRange("A28:G28").values = [["Variation group", "Identities", "Mean FRR reduction", "CI low", "CI high", "Improved", "BH-adjusted p"]];
summary.getRange("A29:G31").writeValues(groupOrder.map((group) => {
  const row = strictK13.find((item) => item.variation_group === group);
  return [group, row.identities, row.mean_frr_reduction, row.ci95_low, row.ci95_high, row.fraction_improved, row.wilcoxon_p_bh];
}));
summary.getRange("A28:G31").format.borders = { preset: "all", style: "thin", color: border };
summary.getRange("A28:G28").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("C29:F31").format.numberFormat = "0.00%";
summary.getRange("G29:G31").format.numberFormat = "0.00E+00";
summary.getRange("A29").format.fill = paleGreen;
summary.getRange("A30").format.fill = paleAmber;
summary.getRange("A31").format.fill = paleRed;

const strictRescue = rescue.filter((row) => row.target_far === 0.001 && row.transition === "K1_to_K3");
summary.getRange("A35:F35").values = [["Variation group", "Mean rejected at K=1", "Mean rescued at K=3", "Rescue rate", "Worsened rate", "Net probe reduction"]];
summary.getRange("A36:F38").writeValues(groupOrder.map((group) => {
  const row = strictRescue.find((item) => item.variation_group === group);
  return [group, row.from_rejected_mean, row.rescued_mean, row.rescue_rate_mean, row.worsened_rate_mean, row.net_reduction_rate_mean];
}));
summary.getRange("A35:F38").format.borders = { preset: "all", style: "thin", color: border };
summary.getRange("A35:F35").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("D36:F38").format.numberFormat = "0.00%";

summary.getRange("A42:F44").values = [
  ["Decision", "Use K=3 as the practical default: it captures nearly all benefit at much lower enrollment cost than K=10.", "", "", "", ""],
  ["Scientific finding", "The benefit is strongest for high-variation identities; the K=1 to K=3 paired FRR reduction is 5.53 percentage points.", "", "", "", ""],
  ["Next experiment", "Compare one or two pretrained face models under this exact frozen paired protocol; do not train a new model from scratch yet.", "", "", "", ""],
];
for (let row = 42; row <= 44; row += 1) summary.mergeCells(`B${row}:F${row}`);
summary.getRange("A42:A44").format.font = { name: fontFamily, bold: true, color: navy };
summary.getRange("B42:F44").format.wrapText = true;

summary.getRange("A2:P44").format.font.name = fontFamily;
summary.getRange("A:A").format.columnWidth = 25;
summary.getRange("B:B").format.columnWidth = 27;
summary.getRange("C:F").format.columnWidth = 20;
summary.getRange("G:G").format.columnWidth = 18;
summary.getRange("A42:F44").format.rowHeight = 36;

const tarChart = summary.charts.add("line", summary.getRange("A12:B16"));
tarChart.title = "Paired common-probe TAR (target FAR 0.001)";
tarChart.titleTextStyle.typeface = fontFamily;
tarChart.legend = { position: "bottom", textStyle: { typeface: fontFamily } };
tarChart.xAxis = { axisType: "textAxis", textStyle: { typeface: fontFamily } };
tarChart.yAxis = { numberFormatCode: "0.0%", numberFormatSourceLinked: false, textStyle: { typeface: fontFamily } };
tarChart.setPosition("I4", "P17");

const gainChart = summary.charts.add("line", summary.getRange("A20:B24"));
gainChart.title = "Mean paired FRR reduction (target FAR 0.001)";
gainChart.titleTextStyle.typeface = fontFamily;
gainChart.legend = { position: "bottom", textStyle: { typeface: fontFamily } };
gainChart.xAxis = { axisType: "textAxis", textStyle: { typeface: fontFamily } };
gainChart.yAxis = { numberFormatCode: "0.0%", numberFormatSourceLinked: false, textStyle: { typeface: fontFamily } };
gainChart.setPosition("I19", "P33");

const protocolRows = [
  ["Parameter", "Value"],
  ["Cohort", metadata.cohort],
  ["Protocol", metadata.protocol],
  ["Development identities", 243],
  ["Test identities", 552],
  ["Excluded identities", 126],
  ["Common test probes per repeat", 104639],
  ["Enrollment sizes", metadata.config.enrollment_sizes.join(", ")],
  ["Target FARs", metadata.config.target_fars.join(", ")],
  ["Repeats", metadata.config.repeats],
  ["Development impostor pairs / repeat", metadata.config.dev_impostor_pairs],
  ["Test impostor pairs / repeat", metadata.config.test_impostor_pairs],
  ["Bootstrap repeats", metadata.config.bootstrap_repeats],
  ["Threshold source", "Development scores only; independently estimated for each K"],
  ["Paired unit", "Same probe image and identity across enrollment sizes"],
  ["Multiplicity control", "Benjamini-Hochberg within each target FAR"],
  ["Embedding file SHA-256", metadata.inputs.embeddings_sha256],
  ["Source results", resultsDir],
];
protocolSheet.getRange("A1:B18").writeValues(protocolRows);
protocolSheet.getRange("A1:B18").format.font = { name: fontFamily, size: 10, color: "#1F2937" };
protocolSheet.getRange("A1:B1").format = { fill: navy, font: { name: fontFamily, bold: true, color: "#FFFFFF" } };
protocolSheet.getRange("A1:B18").format.borders = { insideHorizontal: { style: "thin", color: border } };
protocolSheet.getRange("A:A").format.columnWidth = 38;
protocolSheet.getRange("B:B").format.columnWidth = 82;
protocolSheet.getRange("B2:B18").format.wrapText = true;
protocolSheet.freezePanes.freezeRows(1);
protocolSheet.showGridLines = false;

summary.tabColor = navy;
verificationSheet.tabColor = teal;
gainSheet.tabColor = red;
rescueSheet.tabColor = green;
groupSheet.tabColor = amber;
comparisonSheet.tabColor = "#5B9BD5";
protocolSheet.tabColor = "#A5A5A5";

workbook.recalculate();
await fs.mkdir(previewDir, { recursive: true });

const summaryCheck = await workbook.inspect({
  kind: "table", range: "Summary!A2:G44", include: "values,formulas",
  tableMaxRows: 50, tableMaxCols: 8,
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
  ["Summary", "A1:P44"],
  ["Verification", `A1:${verificationInfo.endLetter}${verificationInfo.endRow}`],
  ["Paired FRR gains", `A1:${gainInfo.endLetter}${gainInfo.endRow}`],
  ["Probe rescue", `A1:${rescueInfo.endLetter}${rescueInfo.endRow}`],
  ["Variation groups", `A1:${groupInfo.endLetter}${groupInfo.endRow}`],
  ["Protocol comparison", `A1:${comparisonInfo.endLetter}${comparisonInfo.endRow}`],
  ["Protocol", "A1:B18"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1.2, format: "png" });
  await fs.writeFile(path.join(previewDir, `${sheetName.replaceAll(" ", "_")}.png`), new Uint8Array(await preview.arrayBuffer()));
}

await fs.mkdir(outputDir, { recursive: true });
const outputPath = path.join(outputDir, "paired_enrollment_analysis.xlsx");
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(outputPath);
const savedWorkbook = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
const savedCheck = await savedWorkbook.inspect({ kind: "sheet,table", maxChars: 6000, tableMaxRows: 5, tableMaxCols: 8 });
console.log(savedCheck.ndjson);
console.log(`Saved workbook to ${outputPath}`);
