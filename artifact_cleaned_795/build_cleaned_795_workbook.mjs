import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const builderDir = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(builderDir, "..");
const resultsDir = path.join(projectRoot, "ket_qua_cleaned_795");
const outputDir = path.join(projectRoot, "outputs", "cleaned_795_summary");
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
      const numeric = raw !== "" && Number.isFinite(Number(raw));
      record[header] = numeric ? Number(raw) : raw;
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

const verification = await readCsv("verification_summary_by_k.csv");
const groups = await readCsv("variation_group_performance.csv");
const correlations = await readCsv("variation_frr_correlation_summary.csv");
const exclusions = await readCsv("excluded_identities.csv");
const metrics = await readCsv("identity_variation_metrics_cleaned.csv");
const protocol = JSON.parse(
  await fs.readFile(path.join(resultsDir, "variation_group_protocol.json"), "utf8"),
);
const metadata = JSON.parse(
  await fs.readFile(path.join(resultsDir, "run_metadata.json"), "utf8"),
);

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Summary");
const verificationSheet = workbook.worksheets.add("Verification");
const groupSheet = workbook.worksheets.add("Variation groups");
const correlationSheet = workbook.worksheets.add("Correlations");
const exclusionSheet = workbook.worksheets.add("Exclusions");
const protocolSheet = workbook.worksheets.add("Protocol");

const fontFamily = "Arial";
const navy = "#17365D";
const blue = "#D9EAF7";
const teal = "#0F766E";
const green = "#16A34A";
const amber = "#D97706";
const red = "#DC2626";
const paleGreen = "#E2F0D9";
const paleAmber = "#FFF2CC";
const paleRed = "#FCE8E6";
const border = "#D9E2F3";

function cleanValue(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "number" && !Number.isFinite(value)) return "";
  return value;
}

function writeRecords(sheet, records, selectedColumns = null) {
  const headers = selectedColumns ?? Object.keys(records[0] ?? {});
  const matrix = [
    headers,
    ...records.map((record) => headers.map((header) => cleanValue(record[header]))),
  ];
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
  sheet.getRange(`A1:${endLetter}1`).format.rowHeight = 34;
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(1);
  sheet.showGridLines = false;
  return { headers, endRow, endLetter };
}

const verificationColumns = [
  "enrollment_size",
  "target_far",
  "threshold_mean",
  "threshold_std",
  "test_far_micro_mean",
  "test_far_micro_std",
  "test_tar_micro_mean",
  "test_tar_micro_std",
  "test_tar_macro_mean",
  "variation_frr_spearman_mean",
  "test_auc_mean",
  "test_eer_mean",
];
const groupColumns = [
  "variation_group",
  "enrollment_size",
  "target_far",
  "test_identities",
  "variation_score_mean",
  "test_tar_micro_mean",
  "test_frr_micro_mean",
  "test_frr_macro_mean",
  "test_frr_macro_std",
  "test_frr_macro_ci95_low_mean",
  "test_frr_macro_ci95_high_mean",
];
const correlationColumns = [
  "variation_metric",
  "enrollment_size",
  "target_far",
  "pearson_mean",
  "pearson_std",
  "spearman_mean",
  "spearman_std",
];
const exclusionColumns = [
  "identity",
  "n_images",
  "variation_score",
  "centroid_similarity_q05",
  "suggested_priority",
  "exclusion_decision",
  "exclusion_reason",
];

const verificationInfo = writeRecords(verificationSheet, verification, verificationColumns);
const groupInfo = writeRecords(groupSheet, groups, groupColumns);
const correlationInfo = writeRecords(correlationSheet, correlations, correlationColumns);
const exclusionInfo = writeRecords(exclusionSheet, exclusions, exclusionColumns);

for (const [sheet, info] of [
  [verificationSheet, verificationInfo],
  [groupSheet, groupInfo],
  [correlationSheet, correlationInfo],
  [exclusionSheet, exclusionInfo],
]) {
  info.headers.forEach((header, index) => {
    const col = columnLetter(index);
    let width = 16;
    if (header === "variation_metric") width = 36;
    if (header.includes("reason")) width = 64;
    if (header === "identity") width = 16;
    sheet.getRange(`${col}:${col}`).format.columnWidth = width;
    if (
      header.includes("far") ||
      header.includes("tar") ||
      header.includes("frr") ||
      header.includes("score") ||
      header.includes("threshold") ||
      header.includes("eer") ||
      header.includes("auc") ||
      header.includes("pearson") ||
      header.includes("spearman")
    ) {
      sheet.getRange(`${col}2:${col}${info.endRow}`).format.numberFormat = "0.0000";
    }
  });
}

const groupColumn = columnLetter(groupColumns.indexOf("variation_group"));
const groupRange = groupSheet.getRange(`${groupColumn}2:${groupColumn}${groupInfo.endRow}`);
groupRange.conditionalFormats.add("containsText", {
  text: "low",
  format: { fill: paleGreen, font: { color: green, bold: true } },
});
groupRange.conditionalFormats.add("containsText", {
  text: "medium",
  format: { fill: paleAmber, font: { color: amber, bold: true } },
});
groupRange.conditionalFormats.add("containsText", {
  text: "high",
  format: { fill: paleRed, font: { color: red, bold: true } },
});

const priorityCol = columnLetter(exclusionColumns.indexOf("suggested_priority"));
const priorityRange = exclusionSheet.getRange(`${priorityCol}2:${priorityCol}${exclusionInfo.endRow}`);
priorityRange.conditionalFormats.add("containsText", {
  text: "critical",
  format: { fill: paleRed, font: { color: red, bold: true } },
});
priorityRange.conditionalFormats.add("containsText", {
  text: "high",
  format: { fill: paleAmber, font: { color: amber, bold: true } },
});

summary.showGridLines = false;
summary.getRange("A2:H2").format.borders = {
  bottom: { style: "medium", color: navy },
};
summary.getRange("A2").values = [["Intra-personal variation analysis: cleaned_795"]];
summary.getRange("A2").format.font = {
  name: fontFamily,
  size: 16,
  bold: true,
  color: "#1F2937",
};
summary.getRange("A4:D4").values = [["Cohort", "Count", "Protocol", "Value"]];
summary.getRange("A5:B8").values = [
  ["Original identities", metrics.length + exclusions.length],
  ["Excluded identities", exclusions.length],
  ["Cleaned identities", metrics.length],
  ["Development / test", `${metadata.cleaned_validation.development_identities} / ${metadata.cleaned_validation.test_identities}`],
];
summary.getRange("C5:D8").values = [
  ["Primary variation metric", protocol.primary_metric],
  ["Low max", protocol.low_max_inclusive],
  ["Medium max", protocol.medium_max_inclusive],
  ["Group cutoff source", protocol.cutoff_source],
];
summary.getRange("A4:D8").format.borders = { preset: "all", style: "thin", color: border };
summary.getRange("A4:D4").format = {
  fill: navy,
  font: { name: fontFamily, bold: true, color: "#FFFFFF" },
};
summary.getRange("D6:D7").format.numberFormat = "0.0000";

const strictVerification = verification
  .filter((row) => row.target_far === 0.001)
  .sort((a, b) => a.enrollment_size - b.enrollment_size);
summary.getRange("A11:F11").values = [[
  "Enrollment K",
  "Test TAR",
  "Test FAR",
  "EER",
  "Spearman variation-FRR",
  "Incremental TAR gain",
]];
summary.getRange("A12:E15").writeValues(
  strictVerification.map((row) => [
    row.enrollment_size,
    row.test_tar_micro_mean,
    row.test_far_micro_mean,
    row.test_eer_mean,
    row.variation_frr_spearman_mean,
  ]),
);
summary.getRange("F12").values = [[""]];
summary.getRange("F13:F15").formulas = [["=B13-B12"], ["=B14-B13"], ["=B15-B14"]];
summary.getRange("A11:F15").format.borders = { preset: "all", style: "thin", color: border };
summary.getRange("A11:F11").format = {
  fill: navy,
  font: { name: fontFamily, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  wrapText: true,
};
summary.getRange("B12:F15").format.numberFormat = "0.00%";

const strictGroups = groups.filter((row) => row.target_far === 0.001);
summary.getRange("A19:D19").values = [["Enrollment K", "Low FRR", "Medium FRR", "High FRR"]];
const kValues = [1, 3, 5, 10];
summary.getRange("A20:D23").writeValues(
  kValues.map((k) => [
    k,
    strictGroups.find((row) => row.enrollment_size === k && row.variation_group === "low").test_frr_macro_mean,
    strictGroups.find((row) => row.enrollment_size === k && row.variation_group === "medium").test_frr_macro_mean,
    strictGroups.find((row) => row.enrollment_size === k && row.variation_group === "high").test_frr_macro_mean,
  ]),
);
summary.getRange("A19:D23").format.borders = { preset: "all", style: "thin", color: border };
summary.getRange("A19:D19").format = {
  fill: navy,
  font: { name: fontFamily, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
};
summary.getRange("B20:D23").format.numberFormat = "0.00%";

summary.getRange("A26:F27").values = [
  ["Main finding", "K=1 to K=3 produces the largest TAR gain; gains after K=5 are minimal.", "", "", "", ""],
  ["Interpretation", "Higher intra-personal variation remains associated with higher FRR after label-noise exclusion.", "", "", "", ""],
];
summary.mergeCells("B26:F26");
summary.mergeCells("B27:F27");
summary.getRange("A26:A27").format.font = { name: fontFamily, bold: true, color: navy };
summary.getRange("B26:F27").format.wrapText = true;
summary.getRange("A2:H27").format.font.name = fontFamily;
summary.getRange("A:A").format.columnWidth = 26;
summary.getRange("B:B").format.columnWidth = 24;
summary.getRange("C:C").format.columnWidth = 24;
summary.getRange("D:D").format.columnWidth = 24;
summary.getRange("E:F").format.columnWidth = 25;
summary.getRange("A26:F27").format.rowHeight = 34;

const tarChart = summary.charts.add("line", summary.getRange("A11:B15"));
tarChart.title = "Test TAR by enrollment size (target FAR 0.001)";
tarChart.titleTextStyle.typeface = fontFamily;
tarChart.legend = { position: "bottom", textStyle: { typeface: fontFamily } };
tarChart.xAxis = { axisType: "textAxis", textStyle: { typeface: fontFamily } };
tarChart.yAxis = {
  numberFormatCode: "0.0%",
  numberFormatSourceLinked: false,
  textStyle: { typeface: fontFamily },
};
tarChart.setPosition("H4", "P15");

const frrChart = summary.charts.add("line", summary.getRange("A19:D23"));
frrChart.title = "Macro FRR by variation group (target FAR 0.001)";
frrChart.titleTextStyle.typeface = fontFamily;
frrChart.legend = { position: "bottom", textStyle: { typeface: fontFamily } };
frrChart.xAxis = { axisType: "textAxis", textStyle: { typeface: fontFamily } };
frrChart.yAxis = {
  numberFormatCode: "0.0%",
  numberFormatSourceLinked: false,
  textStyle: { typeface: fontFamily },
};
frrChart.setPosition("H17", "P29");

const protocolRows = [
  ["Parameter", "Value"],
  ["Cohort", "cleaned_795"],
  ["Embedding model", metadata.model_from_notebook],
  ["Excluded identity policy", metadata.data_policy],
  ["Development identities", metadata.cleaned_validation.development_identities],
  ["Test identities", metadata.cleaned_validation.test_identities],
  ["Target FARs", metadata.config.target_fars.join(", ")],
  ["Enrollment sizes", metadata.config.enrollment_sizes.join(", ")],
  ["Repeats", metadata.config.repeats],
  ["Primary metric", protocol.primary_metric],
  ["Low max inclusive", protocol.low_max_inclusive],
  ["Medium max inclusive", protocol.medium_max_inclusive],
  ["Cutoff source", protocol.cutoff_source],
  ["Threshold selection", "Development impostor scores only"],
  ["Source results", resultsDir],
];
protocolSheet.getRange("A1:B15").writeValues(protocolRows);
protocolSheet.getRange("A1:B15").format.font = { name: fontFamily, size: 10, color: "#1F2937" };
protocolSheet.getRange("A1:B1").format = {
  fill: navy,
  font: { name: fontFamily, bold: true, color: "#FFFFFF" },
};
protocolSheet.getRange("A1:B15").format.borders = {
  insideHorizontal: { style: "thin", color: border },
};
protocolSheet.getRange("A:A").format.columnWidth = 34;
protocolSheet.getRange("B:B").format.columnWidth = 72;
protocolSheet.getRange("B2:B15").format.wrapText = true;
protocolSheet.freezePanes.freezeRows(1);
protocolSheet.showGridLines = false;

summary.tabColor = navy;
verificationSheet.tabColor = teal;
groupSheet.tabColor = amber;
correlationSheet.tabColor = "#5B9BD5";
exclusionSheet.tabColor = red;
protocolSheet.tabColor = "#A5A5A5";

workbook.recalculate();
await fs.mkdir(previewDir, { recursive: true });

const summaryCheck = await workbook.inspect({
  kind: "table",
  range: "Summary!A2:F27",
  include: "values,formulas",
  tableMaxRows: 30,
  tableMaxCols: 8,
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
  ["Summary", "A1:P29"],
  ["Verification", `A1:${verificationInfo.endLetter}${verificationInfo.endRow}`],
  ["Variation groups", `A1:${groupInfo.endLetter}${groupInfo.endRow}`],
  ["Correlations", `A1:${correlationInfo.endLetter}${correlationInfo.endRow}`],
  ["Exclusions", "A1:G20"],
  ["Protocol", "A1:B15"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1.2, format: "png" });
  await fs.writeFile(
    path.join(previewDir, `${sheetName.replaceAll(" ", "_")}.png`),
    new Uint8Array(await preview.arrayBuffer()),
  );
}

await fs.mkdir(outputDir, { recursive: true });
const outputPath = path.join(outputDir, "cleaned_795_analysis.xlsx");
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(outputPath);
const savedWorkbook = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
const savedCheck = await savedWorkbook.inspect({
  kind: "sheet,table",
  maxChars: 5000,
  tableMaxRows: 4,
  tableMaxCols: 8,
});
console.log(savedCheck.ndjson);
console.log(`Saved workbook to ${outputPath}`);
