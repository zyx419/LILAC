"""
Description : This file implements the function to evaluation accuracy of log parsing
Author      : LogPAI team
License     : MIT
"""

import csv
import difflib
import os
import re
import sys
import textwrap
import pandas as pd
from collections import defaultdict
try:
    from scipy.misc import comb
except ImportError as e:
    from scipy.special import comb
from tqdm import tqdm


def _write_trace_csv(headers, rows, csv_path, summary=None):
    if csv_path is None:
        return
    csv_dir = os.path.dirname(csv_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
    summary = summary or {}
    summary_headers = list(summary.keys())
    summary_values = list(summary.values())
    string_rows = [[str(value) for value in row] for row in rows]
    if not string_rows:
        string_rows = [[''] * len(headers)]
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers + summary_headers)
        for row in string_rows:
            writer.writerow(row + summary_values)
    print(f"Trace CSV saved to: {csv_path}")


def _clear_trace_metadata(mask, value):
    offset = 0
    for line in value.split('\n'):
        if re.fullmatch(r"\.\.\. \+\d+ more", line):
            mask[offset:offset + len(line)] = [False] * len(line)
            offset += len(line) + 1
            continue
        prefix = re.match(r"^\d+: ", line)
        if prefix is not None:
            mask[offset:offset + prefix.end()] = [False] * prefix.end()
            if prefix.end() < len(line) and line[prefix.end()] in "'\"":
                mask[offset + prefix.end()] = False
        suffix = re.search(r" (?:\(\d+:\[[\d,]*\]\)|\(\d+\)|\[[^\]]+:-?\d+\])$", line)
        if suffix is not None:
            mask[offset + suffix.start():offset + suffix.end()] = [False] * (suffix.end() - suffix.start())
            quote_index = suffix.start() - 1
            if prefix is not None and quote_index >= 0 and line[quote_index] in "'\"":
                mask[offset + quote_index] = False
        offset += len(line) + 1


def _trace_diff_masks(left, right):
    left_mask = [False] * len(left)
    right_mask = [False] * len(right)
    matcher = difflib.SequenceMatcher(None, left, right, autojunk=False)
    for tag, left_start, left_end, right_start, right_end in matcher.get_opcodes():
        if tag != 'equal':
            left_mask[left_start:left_end] = [True] * (left_end - left_start)
            right_mask[right_start:right_end] = [True] * (right_end - right_start)
    _clear_trace_metadata(left_mask, left)
    _clear_trace_metadata(right_mask, right)
    return left_mask, right_mask


def _color_trace_text(value, mask):
    if mask is None or not any(mask):
        return value
    parts = []
    start = 0
    while start < len(value):
        changed = mask[start]
        end = start + 1
        while end < len(value) and mask[end] == changed:
            end += 1
        text = value[start:end]
        parts.append('\033[31m{}\033[0m'.format(text) if changed else text)
        start = end
    return ''.join(parts)


def _print_trace_table(headers, rows, column_widths=None, diff_columns=(1, 2), total_width=None):
    """Print a dependency-free, column-aligned trace table."""
    string_rows = [[str(value) for value in row] for row in rows]
    if column_widths is None:
        widths = [len(header) for header in headers]
        for row in string_rows:
            for index, value in enumerate(row):
                widths[index] = max(widths[index], len(value))
    else:
        widths = [max(len(header), column_widths[index]) for index, header in enumerate(headers)]
    if total_width is not None:
        if len(widths) != 4:
            raise ValueError("total_width requires a four-column trace table")
        separator_width = 3 * (len(widths) - 1)
        available_width = total_width - widths[0] - widths[3] - separator_width
        template_width = available_width // 2
        minimum_template_width = max(len(headers[1]), len(headers[2]))
        if template_width < minimum_template_width:
            minimum_total_width = widths[0] + widths[3] + separator_width + 2 * minimum_template_width
            raise ValueError("table_width must be at least {} for this table".format(minimum_total_width))
        widths[1] = template_width
        widths[2] = template_width

    def visible_length(value):
        return len(re.sub(r'\033\[[0-9;]*m', '', value))

    def format_row(row):
        return " | ".join(value + ' ' * max(0, widths[index] - visible_length(value)) for index, value in enumerate(row))

    def wrap_cell(value, width, mask=None):
        lines = []
        offset = 0
        for paragraph in value.split("\n"):
            wrapped_lines = textwrap.wrap(paragraph, width=width, break_long_words=True, break_on_hyphens=False) or [""]
            cursor = 0
            for wrapped_line in wrapped_lines:
                line_start = paragraph.find(wrapped_line, cursor)
                if line_start < 0:
                    line_start = cursor
                line_end = line_start + len(wrapped_line)
                line_mask = mask[offset + line_start:offset + line_end] if mask is not None else None
                lines.append(_color_trace_text(wrapped_line, line_mask))
                cursor = line_end
            offset += len(paragraph) + 1
        return lines

    print(format_row(headers))
    print("-+-".join("-" * width for width in widths))
    for row in string_rows:
        masks = [None] * len(row)
        if diff_columns is not None and len(diff_columns) == 2 and max(diff_columns) < len(row) and row[diff_columns[0]] != row[diff_columns[1]]:
            masks[diff_columns[0]], masks[diff_columns[1]] = _trace_diff_masks(row[diff_columns[0]], row[diff_columns[1]])
        wrapped_cells = [wrap_cell(value, widths[index], masks[index]) for index, value in enumerate(row)]
        row_height = max(len(cell_lines) for cell_lines in wrapped_cells)
        for line_number in range(row_height):
            print(format_row([cell_lines[line_number] if line_number < len(cell_lines) else "" for cell_lines in wrapped_cells]))

def evaluate(df_groundtruth, df_parsedlog, filter_templates=None, trace=False, trace_result="all", trace_csv_path=None, trace_table_width=None):
    """ Evaluation function to org_benchmark log parsing accuracy
    
    Arguments
    ---------
        groundtruth : str
            file path of groundtruth structured csv file 
        parsedresult : str
            file path of parsed structured csv file

    Returns
    -------
        f_measure : float
        accuracy : float
    """ 
    # df_groundtruth = pd.read_csv(groundtruth)
    # df_parsedlog = pd.read_csv(parsedresult)
    # Remove invalid groundtruth event Ids
    null_logids = df_groundtruth[~df_groundtruth['EventTemplate'].isnull()].index
    df_groundtruth = df_groundtruth.loc[null_logids]
    df_parsedlog = df_parsedlog.loc[null_logids]
    (GA, FGA) = get_accuracy(df_groundtruth['EventTemplate'], df_parsedlog['EventTemplate'], filter_templates, trace=trace, trace_result=trace_result, trace_csv_path=trace_csv_path, trace_table_width=trace_table_width)
    print('Grouping_Accuracy (GA): %.4f, FGA: %.4f,'%(GA, FGA))
    return GA, FGA

def get_accuracy(series_groundtruth, series_parsedlog, filter_templates=None, trace=False, trace_result="all", trace_csv_path=None, trace_table_width=None):
    """ Compute accuracy metrics between log parsing results and ground truth
    
    Arguments
    ---------
        series_groundtruth : pandas.Series
            A sequence of groundtruth event Ids
        series_parsedlog : pandas.Series
            A sequence of parsed event Ids
        debug : bool, default False
            print error log messages when set to True

    Returns
    -------
        precision : float
        recall : float
        f_measure : float
        accuracy : float
    """
    series_groundtruth_valuecounts = series_groundtruth.value_counts()
    series_parsedlog_valuecounts = series_parsedlog.value_counts()
    df_combined = pd.concat([series_groundtruth, series_parsedlog], axis=1, keys=['groundtruth', 'parsedlog'])
    grouped_df = df_combined.groupby('groundtruth')
    accurate_events = 0 # determine how many lines are correctly parsed
    accurate_templates = 0
    if filter_templates is not None:
        filter_identify_templates = set()
    if trace_result not in ("all", "pass", "fail"):
        raise ValueError("trace_result must be 'all', 'pass', or 'fail'")
    trace_rows = []
    if trace:
        print("\n========== GA/FGA calculation trace ==========")
        print(f"Total log rows: {len(series_groundtruth)}")
        print(f"Ground-truth log template groups: {len(series_groundtruth_valuecounts)}")
        print(f"Identified log template groups: {len(series_parsedlog_valuecounts)}")
        print("Rows are paired by pandas index; LineId is not used here.")
    # for ground_truthId in tqdm(series_groundtruth_valuecounts.index):
    for group_number, (ground_truthId, group) in enumerate(tqdm(grouped_df, disable=trace), start=1):
        # logIds = series_groundtruth[series_groundtruth == ground_truthId].index
        series_parsedlog_logId_valuecounts = group['parsedlog'].value_counts()
        parsed_template_items = [f"{index}: {template!r}" if series_parsedlog_logId_valuecounts.size == 1 else f"{index}: {template!r} ({count})" for index, (template, count) in enumerate(series_parsedlog_logId_valuecounts.items(), start=1)]
        parsed_templates = "\n".join(parsed_template_items[:3])
        if len(parsed_template_items) > 3:
            parsed_templates += f"\n... +{len(parsed_template_items) - 3} more"
        if filter_templates is not None and ground_truthId in filter_templates:
            for parsed_eventId in series_parsedlog_logId_valuecounts.index:
                filter_identify_templates.add(parsed_eventId)
        result = ""
        if series_parsedlog_logId_valuecounts.size == 1:
            parsed_eventId = series_parsedlog_logId_valuecounts.index[0]
            if len(group) == series_parsedlog[series_parsedlog == parsed_eventId].size:
                if (filter_templates is None) or (ground_truthId in filter_templates):
                    accurate_events += len(group)
                    accurate_templates += 1
                    result = "CORRECT"
                else:
                    result = "EXCLUDED"
            else:
                result = "MERGED"
        else:
            result = "SPLIT"
        result_matches_filter = trace_result == "all" or (trace_result == "pass" and result == "CORRECT") or (trace_result == "fail" and result != "CORRECT")
        if trace and result_matches_filter:
            trace_rows.append([group_number, f"{ground_truthId} ({len(group)})", f"{parsed_templates} ({len(group)}:[{','.join(str(index) for index in group.index.tolist()[:10])}])", result])
    if trace:
        print("\nGroup-by-group checks:")
        _print_trace_table(["#", "Ground-truth log template", "Identified log template(s) : (rows:indexes)", "Result"], trace_rows, column_widths=[len(str(len(grouped_df))), 120, 120, 8], total_width=trace_table_width)
        print(f"Summary: failed rows = {len(series_groundtruth) - accurate_events} / {len(series_groundtruth)}")
        print(f"Summary: correctly grouped log templates = {accurate_templates} / {len(series_groundtruth_valuecounts)} (ground-truth), {accurate_templates} / {len(series_parsedlog_valuecounts)} (identified)")
    # print("filter templates: ", len(filter_templates))
    # print("total messages: ", len(series_groundtruth[series_groundtruth.isin(filter_templates)]))
    # print("set of total: ", len(filter_identify_templates))
    # print(accurate_events, accurate_templates)
    if filter_templates is not None:
        GA = float(accurate_events) / len(series_groundtruth[series_groundtruth.isin(filter_templates)])
        PGA = float(accurate_templates) / len(filter_identify_templates)
        RGA = float(accurate_templates) / len(filter_templates)
    else:
        GA = float(accurate_events) / len(series_groundtruth)
        PGA = float(accurate_templates) / len(series_parsedlog_valuecounts)
        RGA = float(accurate_templates) / len(series_groundtruth_valuecounts)
    # print(FGA, RGA)
    FGA = 0.0
    if PGA != 0 or RGA != 0:
        FGA = 2 * (PGA * RGA) / (PGA + RGA)
    if trace:
        ga_denominator = len(series_groundtruth[series_groundtruth.isin(filter_templates)]) if filter_templates is not None else len(series_groundtruth)
        pga_denominator = len(filter_identify_templates) if filter_templates is not None else len(series_parsedlog_valuecounts)
        rga_denominator = len(filter_templates) if filter_templates is not None else len(series_groundtruth_valuecounts)
        _write_trace_csv(["#", "Ground-truth log template", "Identified log template(s) : (rows:indexes)", "Result"], trace_rows, trace_csv_path, {"Accurate events": accurate_events, "Total rows": ga_denominator, "Correct grouping templates": accurate_templates, "Identified template groups": pga_denominator, "Ground-truth template groups": rga_denominator, "GA": GA, "PGA": PGA, "RGA": RGA, "FGA": FGA})
        print("\n========== Final calculation ==========")
        print(f"GA  = accurate_events / log_rows = {accurate_events} / {ga_denominator} = {GA:.6f}")
        print(f"PGA = correctly_grouped_log_templates / identified_log_template_groups = {accurate_templates} / {pga_denominator} = {PGA:.6f}")
        print(f"RGA = correctly_grouped_log_templates / ground-truth_log_template_groups = {accurate_templates} / {rga_denominator} = {RGA:.6f}")
        print(f"FGA = 2 * PGA * RGA / (PGA + RGA) = {FGA:.6f}")
    return GA, FGA







