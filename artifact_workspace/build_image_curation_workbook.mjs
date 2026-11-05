import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const projectRoot = path.resolve("..");
const inputPath = path.join(
  projectRoot,
  "ket_qua_phan_tich_bo_sung",
  "image_curation",
  "workbook_data.json",
);
const outputDir = path.join(projectRoot, "outputs", "image_curation_review");
const previewDir = path.join(outputDir, "previews");
const data = JSON.parse(await fs.readFile(inputPath, "utf8"));

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Summary");
const identitySheet = workbook.worksheets.add("Identity review");
const imageSheet = workbook.worksheets.add("Image review");
const protocolSheet = workbook.worksheets.add("Protocol");

const fontFamily = "Arial";
const darkBlue = "#1F4E78";
const mediumBlue = "#D9EAF7";
const lightBlue = "#EAF3F8";
const amber = "#FFF2CC";
const lightRed = "#FCE8E6";
const lightGreen = "#E2F0D9";
const borderColor = "#D9E2F3";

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

function writeRecords(sheet, records) {
  if (!records.length) return { headers: [], endRow: 1, endCol: 1 };
  const headers = Object.keys(records[0]);
  const matrix = [
    headers,
    ...records.map((record) => headers.map((header) => cleanValue(record[header]))),
  ];
  sheet.getRange("A1").writeValues(matrix);
  const endRow = matrix.length;
  const endCol = headers.length;
  const endLetter = columnLetter(endCol - 1);
  const used = sheet.getRange(`A1:${endLetter}${endRow}`);
  used.format.font = { name: fontFamily, size: 10, color: "#1F2937" };
  used.format.verticalAlignment = "center";
  sheet.getRange(`A1:${endLetter}1`).format = {
    fill: darkBlue,
    font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "all", style: "thin", color: "#FFFFFF" },
  };
  sheet.getRange(`A2:${endLetter}${endRow}`).format.borders = {
    insideHorizontal: { style: "thin", color: borderColor },
  };
  sheet.getRange(`A1:${endLetter}${endRow}`).format.autofitColumns();
  sheet.getRange(`A1:${endLetter}${endRow}`).format.autofitRows();
  sheet.getRange(`A1:${endLetter}1`).format.rowHeight = 34;
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(1);
  sheet.showGridLines = false;
  return { headers, endRow, endCol, endLetter };
}

const identityInfo = writeRecords(identitySheet, data.identity_review);
const imageInfo = writeRecords(imageSheet, data.image_review);

// Keep long text and file paths readable without making the workbook excessively wide.
for (const [sheet, info] of [
  [identitySheet, identityInfo],
  [imageSheet, imageInfo],
]) {
  for (let index = 0; index < info.headers.length; index += 1) {
    const name = info.headers[index];
    const col = columnLetter(index);
    let width = 14;
    if (name.includes("notes") || name.includes("reason")) width = 30;
    if (name.includes("path") || name.includes("contact_sheet")) width = 38;
    if (name === "identity" || name === "image_name") width = 18;
    sheet.getRange(`${col}:${col}`).format.columnWidth = width;
  }
}

const identityDecisionIndex = identityInfo.headers.indexOf("manual_decision");
const identityDecisionCol = columnLetter(identityDecisionIndex);
identitySheet.getRange(`${identityDecisionCol}2:${identityDecisionCol}${identityInfo.endRow}`).dataValidation = {
  rule: {
    type: "list",
    values: ["pending", "keep", "clean_images", "exclude_identity", "needs_review"],
  },
};

const imageDecisionIndex = imageInfo.headers.indexOf("manual_decision");
const imageDecisionCol = columnLetter(imageDecisionIndex);
imageSheet.getRange(`${imageDecisionCol}2:${imageDecisionCol}${imageInfo.endRow}`).dataValidation = {
  rule: {
    type: "list",
    values: ["pending", "keep", "remove", "needs_review"],
  },
};

const identityPriorityIndex = identityInfo.headers.indexOf("suggested_priority");
if (identityPriorityIndex >= 0) {
  const col = columnLetter(identityPriorityIndex);
  const range = identitySheet.getRange(`${col}2:${col}${identityInfo.endRow}`);
  range.conditionalFormats.add("containsText", {
    text: "critical",
    format: { fill: lightRed, font: { color: "#B91C1C", bold: true } },
  });
  range.conditionalFormats.add("containsText", {
    text: "high",
    format: { fill: amber, font: { color: "#92400E", bold: true } },
  });
}

const imagePriorityIndex = imageInfo.headers.indexOf("review_priority");
if (imagePriorityIndex >= 0) {
  const col = columnLetter(imagePriorityIndex);
  const range = imageSheet.getRange(`${col}2:${col}${imageInfo.endRow}`);
  range.conditionalFormats.add("containsText", {
    text: "critical",
    format: { fill: lightRed, font: { color: "#B91C1C", bold: true } },
  });
  range.conditionalFormats.add("containsText", {
    text: "high",
    format: { fill: amber, font: { color: "#92400E", bold: true } },
  });
}

for (const [sheet, col, endRow] of [
  [identitySheet, identityDecisionCol, identityInfo.endRow],
  [imageSheet, imageDecisionCol, imageInfo.endRow],
]) {
  const range = sheet.getRange(`${col}2:${col}${endRow}`);
  range.format.fill = amber;
  range.conditionalFormats.add("containsText", {
    text: "keep",
    format: { fill: lightGreen, font: { color: "#166534", bold: true } },
  });
  range.conditionalFormats.add("containsText", {
    text: "remove",
    format: { fill: lightRed, font: { color: "#B91C1C", bold: true } },
  });
  range.conditionalFormats.add("containsText", {
    text: "exclude_identity",
    format: { fill: lightRed, font: { color: "#B91C1C", bold: true } },
  });
  range.conditionalFormats.add("containsText", {
    text: "clean_images",
    format: { fill: mediumBlue, font: { color: darkBlue, bold: true } },
  });
}

for (const [sheet, headers, endRow] of [
  [identitySheet, identityInfo.headers, identityInfo.endRow],
  [imageSheet, imageInfo.headers, imageInfo.endRow],
]) {
  headers.forEach((header, index) => {
    if (
      header.includes("fraction") ||
      header.includes("similarity") ||
      header.includes("score")
    ) {
      const col = columnLetter(index);
      sheet.getRange(`${col}2:${col}${endRow}`).format.numberFormat = "0.000";
    }
  });
}

// Summary sheet: live counts update when decisions change.
summary.showGridLines = false;
summary.getRange("A2:F2").format.borders = {
  bottom: { style: "medium", color: darkBlue },
};
summary.getRange("A2").values = [["Image-level curation review"]];
summary.getRange("A2").format.font = {
  name: fontFamily,
  size: 16,
  bold: true,
  color: "#1F2937",
};
summary.getRange("A4:B4").values = [["Identity review", "Count"]];
summary.getRange("A5:A9").values = [
  ["Flagged identities"],
  ["Pending identity decisions"],
  ["Clean images"],
  ["Exclude identity"],
  ["Needs review"],
];
summary.getRange("B5:B9").formulas = [
  [`=COUNTA('Identity review'!$A$2:$A$${identityInfo.endRow})`],
  [`=COUNTIFS('Identity review'!$${identityDecisionCol}$2:$${identityDecisionCol}$${identityInfo.endRow},"pending")`],
  [`=COUNTIFS('Identity review'!$${identityDecisionCol}$2:$${identityDecisionCol}$${identityInfo.endRow},"clean_images")`],
  [`=COUNTIFS('Identity review'!$${identityDecisionCol}$2:$${identityDecisionCol}$${identityInfo.endRow},"exclude_identity")`],
  [`=COUNTIFS('Identity review'!$${identityDecisionCol}$2:$${identityDecisionCol}$${identityInfo.endRow},"needs_review")`],
];
summary.getRange("D4:E4").values = [["Image review", "Count"]];
summary.getRange("D5:D9").values = [
  ["Candidate images"],
  ["Pending image decisions"],
  ["Keep"],
  ["Remove"],
  ["Needs review"],
];
summary.getRange("E5:E9").formulas = [
  [`=COUNTA('Image review'!$A$2:$A$${imageInfo.endRow})`],
  [`=COUNTIFS('Image review'!$${imageDecisionCol}$2:$${imageDecisionCol}$${imageInfo.endRow},"pending")`],
  [`=COUNTIFS('Image review'!$${imageDecisionCol}$2:$${imageDecisionCol}$${imageInfo.endRow},"keep")`],
  [`=COUNTIFS('Image review'!$${imageDecisionCol}$2:$${imageDecisionCol}$${imageInfo.endRow},"remove")`],
  [`=COUNTIFS('Image review'!$${imageDecisionCol}$2:$${imageDecisionCol}$${imageInfo.endRow},"needs_review")`],
];
summary.getRange("A4:B9").format.borders = {
  preset: "all",
  style: "thin",
  color: borderColor,
};
summary.getRange("D4:E9").format.borders = {
  preset: "all",
  style: "thin",
  color: borderColor,
};
summary.getRange("A4:B4").format = {
  fill: darkBlue,
  font: { name: fontFamily, bold: true, color: "#FFFFFF" },
};
summary.getRange("D4:E4").format = {
  fill: darkBlue,
  font: { name: fontFamily, bold: true, color: "#FFFFFF" },
};
summary.getRange("A12:E12").values = [[
  "Workflow",
  "1. Review contact sheet",
  "2. Set identity decision",
  "3. Review candidate images",
  "4. Set image decision",
]];
summary.getRange("A12:E12").format = {
  fill: mediumBlue,
  font: { name: fontFamily, bold: true, color: darkBlue },
  wrapText: true,
};
summary.getRange("A14:E15").values = [
  [
    "Method note",
    "DBSCAN and similarity thresholds only generate review candidates. They do not delete images or establish ground truth.",
    "",
    "",
    "",
  ],
  [
    "Confirmed mixed identities",
    data.protocol.confirmed_mixed_identities.join(", "),
    "",
    "",
    "",
  ],
];
summary.mergeCells("B14:E14");
summary.mergeCells("B15:E15");
summary.getRange("A14:A15").format.font = { name: fontFamily, bold: true };
summary.getRange("B14:E15").format.wrapText = true;
summary.getRange("A2:E15").format.font.name = fontFamily;
summary.getRange("A2:E15").format.verticalAlignment = "center";
summary.getRange("A:A").format.columnWidth = 28;
summary.getRange("B:B").format.columnWidth = 24;
summary.getRange("C:C").format.columnWidth = 24;
summary.getRange("D:D").format.columnWidth = 28;
summary.getRange("E:E").format.columnWidth = 24;
summary.getRange("A12:E12").format.rowHeight = 42;
summary.getRange("A14:E15").format.rowHeight = 42;

// Protocol sheet preserves the reproducible candidate-generation settings.
const protocolRows = Object.entries(data.protocol).map(([key, value]) => [
  key,
  Array.isArray(value) ? value.join(", ") : value,
]);
protocolSheet.getRange("A1:B1").values = [["Parameter", "Value"]];
protocolSheet.getRange("A2").writeValues(protocolRows);
protocolSheet.getRange(`A1:B${protocolRows.length + 1}`).format.font = {
  name: fontFamily,
  size: 10,
  color: "#1F2937",
};
protocolSheet.getRange("A1:B1").format = {
  fill: darkBlue,
  font: { name: fontFamily, bold: true, color: "#FFFFFF" },
};
protocolSheet.getRange(`A1:B${protocolRows.length + 1}`).format.borders = {
  insideHorizontal: { style: "thin", color: borderColor },
};
protocolSheet.getRange("A:A").format.columnWidth = 38;
protocolSheet.getRange("B:B").format.columnWidth = 70;
protocolSheet.getRange(`B2:B${protocolRows.length + 1}`).format.wrapText = true;
protocolSheet.freezePanes.freezeRows(1);
protocolSheet.showGridLines = false;

summary.tabColor = darkBlue;
identitySheet.tabColor = "#5B9BD5";
imageSheet.tabColor = "#9DC3E6";
protocolSheet.tabColor = "#A5A5A5";

workbook.recalculate();
await fs.mkdir(previewDir, { recursive: true });

const summaryCheck = await workbook.inspect({
  kind: "table",
  range: "Summary!A2:E15",
  include: "values,formulas",
  tableMaxRows: 20,
  tableMaxCols: 8,
});
console.log(summaryCheck.ndjson);
const identityCheck = await workbook.inspect({
  kind: "table",
  range: "Identity review!A1:K8",
  include: "values,formulas",
  tableMaxRows: 8,
  tableMaxCols: 11,
});
console.log(identityCheck.ndjson);
const imageCheck = await workbook.inspect({
  kind: "table",
  range: "Image review!A1:N8",
  include: "values,formulas",
  tableMaxRows: 8,
  tableMaxCols: 14,
});
console.log(imageCheck.ndjson);
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});
console.log(errors.ndjson);

for (const [sheetName, range] of [
  ["Summary", "A1:F16"],
  ["Identity review", "A1:K18"],
  ["Image review", "A1:N18"],
  ["Protocol", `A1:B${protocolRows.length + 1}`],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1.4, format: "png" });
  await fs.writeFile(
    path.join(previewDir, `${sheetName.replaceAll(" ", "_")}.png`),
    new Uint8Array(await preview.arrayBuffer()),
  );
}

await fs.mkdir(outputDir, { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(path.join(outputDir, "image_curation_review.xlsx"));
console.log(`Saved workbook to ${path.join(outputDir, "image_curation_review.xlsx")}`);
