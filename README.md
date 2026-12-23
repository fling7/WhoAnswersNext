# Who Answers Next?

A visitor asks at reception, *“Which products can I try here?”* The receptionist brings in a specialist. Can the visitor tell who is answering? Do they understand why the conversation moved?

This repository explores those questions in a virtual exhibition with five conversational agents. You can follow a question from an exhibit to its specialist, read the questionnaire in German and English, and check the results from 65 visitors.

## Try two conversations

Run these commands from the repository root with Python 3.12. Both work offline with the standard library.

```sh
python model/example.py
python verify.py
```

The first command follows two routes to the same specialist. At the cheese counter, the visitor asks the cheese expert directly. At reception, the example supplies a proposed transfer and checks whether the receptionist can involve that expert.

Try changing the exhibit while keeping the receptionist as the first point of contact.

```sh
python model/example.py --agent welcome_host --exhibit vintage_milk_truck
```

The **Heritage Educator** takes this question. The example reads the exhibit assignments and shows which application action would handle the answer. It stops before any text is generated. You can run it without Unity, a server or an API key.

## What visitors reported

Of the 65 visitors, **49 reported a transfer**. Among those 49, 39 found the transfer understandable and could tell who answered. Six more could tell who answered but gave the transfer itself a mixed or lower rating.

The questionnaire also asked two separate questions about the visit. **47 of 65** found the interaction easy overall. **30 of 65** felt that dividing the work among several agents helped them get the information they needed. These are visitors’ own assessments. The questionnaire was independent of system event logs.

## Explore the materials

| If you want to… | Start here |
| --- | --- |
| See which specialist handles each exhibit | [Exhibition assignments](model/exhibition.json) and the [FunctionalMLDS concepts](model/metamodel.json) behind them |
| Understand what visitors were asked to do | [Study procedure and example questions](study/procedure.json) |
| Read the questions and response scales | [German and English questionnaire](study/instrument.json) |
| Inspect the results | [Survey summaries](analysis/survey_summary.json), [paired counts](analysis/paired_counts.json) and [statistical estimates](analysis/paired_analysis.json) |
| See what visitors suggested improving | [Topics and counts from optional comments](study/comment_codes.json) |

## Check the numbers

`python verify.py` checks the exhibit assignments, transfer counts, rating distributions and comment totals. It also recomputes three rank correlations from the paired counts. In each five-by-five table, rows show ratings for ease, responsibility or guidance. Columns show helpfulness. Both scales run from 1 to 5, with 4 and 5 counted as agreement.

Only aggregate results are shared. Individual responses, session identifiers, visitor questions and original comments remain confidential.

<details>
<summary>How the aggregate files were produced</summary>

The study used a German questionnaire alongside free exploration. Participants could ask their own questions. Four people selected “no transfer experienced” on both transfer rating items, leaving 61 numerical pairs. The analysis keeps these four responses separate from the rating scale.

[analyse_survey.py](analysis/analyse_survey.py) calculates item summaries and group totals. [extend_analysis.py](analysis/extend_analysis.py) calculates paired counts, confidence intervals and rank correlations. The original bootstrap used 20,000 paired resamples. Repeating those exact draws requires the original record order.

The following commands require authorised access to the confidential export. They write new outputs under `build/analysis/`. The public checks above work with the files already in this repository.

```sh
python -m pip install -r requirements.txt
python analysis/analyse_survey.py --input /path/to/private-export.json
python analysis/extend_analysis.py --input /path/to/private-export.json
```

</details>
