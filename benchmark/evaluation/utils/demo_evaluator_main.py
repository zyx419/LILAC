"""
This file is part of TA-Eval-Rep.
Copyright (C) 2022 University of Luxembourg
    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, version 3 of the License.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import argparse
import csv
import os
import sys
import time

import pandas as pd


BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO_ROOT = os.path.dirname(BENCHMARK_DIR)
if BENCHMARK_DIR not in sys.path:
    sys.path.insert(0, BENCHMARK_DIR)

from evaluation.utils.PA_calculator import calculate_parsing_accuracy, calculate_parsing_accuracy_lstm
from evaluation.utils.template_level_analysis import evaluate_template_level, evaluate_template_level_lstm
from logparser.utils.evaluator import evaluate


def prepare_results(output_dir, otc, complex, frequent):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    result_file = 'summary_[otc={},complex={},frequent={}].csv'.format(str(otc), str(int(complex)), str(int(frequent)))
    with open(os.path.join(output_dir, result_file), 'w') as csv_file:
        fw = csv.writer(csv_file, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)
        fw.writerow(['Dataset', 'parse_time', 'identified_templates', 'ground_templates', 'GA', 'PA', 'FGA', 'PTA', 'RTA', 'FTA'])

    return result_file


def is_file_empty(file_path):
    with open(file_path, 'r') as file:
        content = file.read()
        return len(content) == 0


def get_trace_csv_path(parsedresult_path, metric, result):
    parsedresult_name = os.path.splitext(os.path.basename(parsedresult_path))[0]
    return os.path.join(REPO_ROOT, '{}_{}_{}_trace.csv'.format(parsedresult_name, metric, result))


def evaluator(dataset, groundtruth_path, parsedresult_path, result_file, otc=False, complex=False, frequent=False, metric="all", result="all", groupby="none", lstm=False, table_width=None):
    """Run the LILAC evaluator on two existing structured CSV files and print calculation traces."""

    print('\n=== Evaluation on %s ===' % dataset)
    parse_time = -1
    print('parsing time: ', parse_time)
    print(parsedresult_path)
    if not os.path.exists(parsedresult_path) or is_file_empty(parsedresult_path):
        print('No output file generated.')
        result_line = dataset + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + '\n'

        with open(os.path.join(os.path.dirname(parsedresult_path) or '.', result_file), 'a') as summary_file:
            summary_file.write(result_line)
        return

    parsedresult = pd.read_csv(parsedresult_path, dtype=str)
    parsedresult.fillna('', inplace=True)
    groundtruth = pd.read_csv(groundtruth_path, dtype=str)
    # Keep the same preprocessing as evaluator_main.py: template normalization is disabled.
    # parsedresult['EventTemplate'] = parsedresult['EventTemplate'].apply(lambda x: correct_single_template(x))
    # groundtruth['EventTemplate'] = groundtruth['EventTemplate'].apply(lambda x: correct_single_template(x))
    filter_templates = None
    if complex != 0:
        print('Evaluate on complex mode: ', complex)
        template_file = groundtruth_path.replace('_structured_corrected.csv', '_templates.csv').replace('_structured.csv', '_templates.csv')
        df = pd.read_csv(template_file)
        if complex == 1:
            df = df[df['EventTemplate'].str.count('<*>') == 0]
        if complex == 2:
            df = df[(df['EventTemplate'].str.count('<*>') >= 1) & (df['EventTemplate'].str.count('<*>') <= 4)]
        if complex == 3:
            df = df[df['EventTemplate'].str.count('<*>') >= 5]
        filter_templates = df['EventTemplate'].tolist()

    if frequent != 0:
        print('Evaluate on frequent mode: ', frequent)
        template_file = groundtruth_path.replace('_structured_corrected.csv', '_templates.csv').replace('_structured.csv', '_templates.csv')
        df = pd.read_csv(template_file)
        df_sorted = df.sort_values('Occurrences')
        if frequent > 0:
            n = int(len(df_sorted) / 100.0 * frequent)
            filter_templates = df_sorted['EventTemplate'].tolist()[:n]
        else:
            n = len(df_sorted) - int(len(df_sorted) / 100.0 * -frequent)
            filter_templates = df_sorted['EventTemplate'].tolist()[n:]

    if filter_templates is not None:
        print('length of filter templates: ', len(filter_templates))

    if filter_templates is not None and len(filter_templates) == 0:
        result_line = dataset + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + ',' + \
                      "None" + '\n'

        with open(os.path.join(os.path.dirname(parsedresult_path) or '.', result_file), 'a') as summary_file:
            summary_file.write(result_line)
        return

    if metric in ('all', 'ga_fga'):
        print('Start compute grouping accuracy')
        start_time = time.time()
        GA, FGA = evaluate(groundtruth, parsedresult, filter_templates, trace=True, trace_result=result, trace_csv_path=get_trace_csv_path(parsedresult_path, 'ga_fga', result), trace_table_width=table_width)
        GA_end_time = time.time() - start_time
        print('Grouping Accuracy calculation done. [Time taken: {:.3f}]'.format(GA_end_time))

    if metric in ('all', 'pa'):
        start_time = time.time()
        if lstm is True:
            PA = calculate_parsing_accuracy_lstm(groundtruth, parsedresult, filter_templates)
            print('Finish calculate_parsing_accuracy_lstm')
        else:
            PA = calculate_parsing_accuracy(groundtruth, parsedresult, filter_templates, trace=True, trace_result=result, trace_groupby=groupby, trace_csv_path=get_trace_csv_path(parsedresult_path, 'pa', result), trace_table_width=table_width)
        PA_end_time = time.time() - start_time
        print('Parsing Accuracy calculation done. [Time taken: {:.3f}]'.format(PA_end_time))

    if metric in ('all', 'fta'):
        start_time = time.time()
        if lstm is True:
            tool_templates, ground_templates, FTA, PTA, RTA = evaluate_template_level_lstm(dataset, groundtruth, parsedresult, filter_templates)
        else:
            tool_templates, ground_templates, FTA, PTA, RTA = evaluate_template_level(dataset, groundtruth, parsedresult, filter_templates, trace=True, trace_result=result, trace_csv_path=get_trace_csv_path(parsedresult_path, 'fta', result), trace_table_width=table_width)
        TA_end_time = time.time() - start_time
        print('Template-level accuracy calculation done. [Time taken: {:.3f}]'.format(TA_end_time))

    if metric == 'all':
        result_line = dataset + ',' + \
                      "{:.2f}".format(parse_time) + ',' + \
                      str(tool_templates) + ',' + \
                      str(ground_templates) + ',' + \
                      "{:.3f}".format(GA) + ',' + \
                      "{:.3f}".format(PA) + ',' + \
                      "{:.3f}".format(FGA) + ',' + \
                      "{:.3f}".format(PTA) + ',' + \
                      "{:.3f}".format(RTA) + ',' + \
                      "{:.3f}".format(FTA) + '\n'

        with open(os.path.join(os.path.dirname(parsedresult_path) or '.', result_file), 'a') as summary_file:
            summary_file.write(result_line)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Print the GA/FGA, PA, and FTA calculation process used by LILAC.')
    parser.add_argument('groundtruth', help='Ground-truth *_structured.csv file')
    parser.add_argument('parsedresult', help='Identified-result *_structured.csv file')
    parser.add_argument('--metric', choices=['all', 'ga_fga', 'pa', 'fta'], default='all', help='Metric group to calculate and print (default: all)')
    parser.add_argument('--result', choices=['all', 'pass', 'fail'], default='all', help='Result rows/groups to print: all, passing only, or all non-passing results (default: all)')
    parser.add_argument('--groupby', choices=['none', 'gt'], default='none', help='PA table ordering: original row order or group rows by ground-truth template (default: none)')
    parser.add_argument('--table-width', type=int, default=None, help='Maximum total console table width; columns 2 and 3 are calculated equally (default: current 120/120 widths)')
    args = parser.parse_args()
    summary_dir = os.path.dirname(args.parsedresult) or '.'
    result_file = prepare_results(summary_dir, otc=False, complex=False, frequent=False)
    evaluator('trace', args.groundtruth, args.parsedresult, result_file, metric=args.metric, result=args.result, groupby=args.groupby, table_width=args.table_width)
