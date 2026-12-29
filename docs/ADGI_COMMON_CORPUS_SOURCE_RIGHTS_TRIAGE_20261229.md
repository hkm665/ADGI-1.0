# Common Corpus source-family rights triage — 2026-12-29

## Decision

This is a preliminary source-family rights triage for the 302-row bounded English review sample at Common Corpus revision `41a168bb09f9f77ab1161c1ad2dd6c82b0172d0b`.

**No source family in this note is approved for ADGI training.** The sample's `license` field is a discovery clue, not a substitute for the original work's applicable license, permission, or provenance. This note does not provide legal advice.

The current action is fail-closed: preserve source identity and isolate records whose exact work-level permission is not established. Do not convert a public URL, free download, or dataset-card license into a training-rights approval.

## Findings from primary-source terms

| Sample collection | Primary-source evidence reviewed | What the evidence establishes | ADGI handling |
|---|---|---|---|
| arXiv | [arXiv license information](https://arxiv.org/help/license) | arXiv offers multiple per-submission licenses. Some allow reuse subject to attribution/share-alike; CC BY-NC-ND restricts commercial use and derivatives; the default perpetual non-exclusive distribution license grants arXiv limited distribution rights and expressly limits reuse by other parties. Different versions of one work can have different licenses. | **HOLD by default.** Require the exact arXiv identifier, version, and license selected for that version. Exclude default non-exclusive, NC, ND, or otherwise incompatible records unless a documented independent permission supports the intended use. Do not infer a blanket arXiv corpus license. |
| OpenAlex | [OpenAlex data license](https://help.openalex.org/about/), [license vocabulary](https://help.openalex.org/data/licenses/) | OpenAlex's catalog/metadata data is released under CC0. Its license vocabulary distinguishes CC BY, BY-SA, BY-NC, BY-ND, public-domain, publisher-specific, and other categories. | **METADATA ONLY unless separately proven.** CC0 for OpenAlex metadata does not automatically grant rights to full-text articles or abstracts reproduced from third-party works. For any text body, require the original work's license and exact version; use OpenAlex metadata as provenance, not as a blanket text license. |
| WTO | [WTO copyright and permissions](https://www.wto.org/english/info_e/copyrights_permissions_e.htm) | Unrestricted official WTO documents and legal texts are free for public use. Other WTO publications may be reproduced for non-commercial purposes with attribution and notification; commercial use requires written permission. | **SPLIT BY DOCUMENT TYPE AND USE.** Only retain records positively identified as unrestricted official documents/legal texts for further review. Hold other publications until the intended use is checked and written permission is obtained where required. |
| SEC | [SEC About EDGAR](https://www.sec.gov/submit-filings/about-edgar) | EDGAR is a public filing system containing documents submitted by companies and individuals. Public access is free; that page does not grant a blanket copyright license to all filed text. | **HOLD pending filing-level provenance and rights review.** Do not treat the SEC hosting location or public accessibility as proof that registrant-submitted narratives, exhibits, attachments, or embedded third-party works are public domain or licensed for model training. |
| Open-Science-Pile | No authoritative, source-family license statement was established from the bounded sample or primary evidence collected in this review. | The collection label alone does not identify the underlying work, repository version, contributor grant, or third-party rights. | **HOLD.** Resolve exact upstream dataset, version, component list, and document-level license/provenance before acquisition. |
| Marianne-Europe | No authoritative, source-family license statement was established from the bounded sample or primary evidence collected in this review. | The collection label alone is insufficient to identify the exact repository and legal terms. | **HOLD.** Resolve the dataset's full source identity and original terms; do not infer permission from the label. |
| reg_docs | The sample label does not by itself identify a unique originating agency or the copyright status of every included item. General U.S. government-work rules contain exceptions for third-party material. See [17 U.S.C. §105](https://www.govinfo.gov/content/pkg/USCODE-2021-title17/html/USCODE-2021-title17-chap1-sec105.htm) and [GovInfo public-domain and copyright policy](https://www.govinfo.gov/about/policies). | U.S. government works prepared by officers/employees as part of official duties are generally not protected by U.S. copyright, but government publications can contain copyrighted material used with permission. | **HOLD until agency and document provenance are known.** Separate official government-authored text from third-party exhibits, comments, attachments, incorporated standards, and other protected content. |

## Cross-cutting rules

1. A license attached to a dataset repository, index, metadata catalog, or software loader does not automatically license every underlying text.
2. Public accessibility, free download, and permission for a host to redistribute are not equivalent to permission for ADGI to reproduce, transform, or train on the text.
3. Record exact source URL/identifier, document/version identity, original rights statement, license URL and version, relevant attribution/share-alike/non-commercial/no-derivatives conditions, and evidence snapshot hash.
4. Keep document text, metadata, and source code rights separate. A source can be usable for metadata while its full text remains unapproved.
5. Privacy triage is independent of copyright review. A document can be licensed yet contain personal information; a clean PII scan does not establish copyright permission.
6. The 302-row sample is stratified and bounded. Its matches prioritize manual review but do not estimate source-wide prevalence or establish source-wide eligibility.

## Required next evidence

For every candidate record before it can enter an approved training manifest:

- exact upstream source family and immutable source revision;
- stable work/document identifier and version;
- original work-level license or affirmative permission evidence;
- license compatibility with the intended training and distribution scenario;
- provenance chain from Common Corpus record to original work;
- privacy and opt-out review independent of the rights decision;
- a human reviewer decision recorded against the exact record hash.

If any required evidence is absent or ambiguous, keep the record out of the training-eligible partition.

## Training gate

`training_eligibility=NOT_APPROVED` and `training_status=NOT_TRAINED` remain unchanged. This triage is a research record only; it does not authorize corpus acquisition at scale, training, or publication.
