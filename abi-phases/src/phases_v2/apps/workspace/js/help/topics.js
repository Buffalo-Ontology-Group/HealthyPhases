// The help pages: one per section, then a glossary, the Assistant and an FAQ.
//
// A page is { id, title, lede, section?, entries: [{ id, title, body }] }. Its
// route is #/help/<id>, and #/help/<id>/<entry> opens it at an entry. Bodies are
// HTML written here; every label of this app is marked with ui(), which renders
// it in bold and records it, so a test can check the label exists in the app.
// Labels of the Nexus pages around the app (its sign-in screen, its sidebar)
// are marked with nexus() instead: they are not in this app's source.

import { esc, helpHref } from '../ui.js';
import { ASSISTANT_EXAMPLES, ASSISTANT_HINT } from '../sections/overview.js';

export const UI_LABELS = new Set();
export const NEXUS_LABELS = new Set();

export function ui(label) {
  UI_LABELS.add(label);
  return `<strong class="ui-label">${esc(label)}</strong>`;
}

export function nexus(label) {
  NEXUS_LABELS.add(label);
  return `<strong class="ui-label">${esc(label)}</strong>`;
}

// A link to another help page or entry, and one into the app.
const page = (topic, entry, text) => `<a href="${helpHref(topic, entry)}">${text}</a>`;
const go = (route, text) => `<a href="${route}">${text}</a>`;
const list = (items) => `<ul>${items.map((item) => `<li>${item}</li>`).join('')}</ul>`;
const numbered = (items) => `<ol>${items.map((item) => `<li>${item}</li>`).join('')}</ol>`;
const p = (text) => `<p>${text}</p>`;
const term = (id, text = id) => page('glossary', id, text);

export const SIGN_IN_URL = 'https://nexus.healthyphases.org';

const gettingStarted = {
  id: 'getting-started',
  title: 'Getting started',
  lede: 'Sign in, open the app, and follow its four steps from papers to findings.',
  entries: [
    {
      id: 'sign-in',
      title: 'Sign in',
      body: numbered([
        `Go to <a href="${SIGN_IN_URL}" target="_blank" rel="noopener noreferrer">nexus.healthyphases.org</a>.`,
        `In ${nexus('Email')}, enter the email address you were invited with, then choose ${nexus('Send sign-in code')}.`,
        `Nexus emails you a 6-digit code. Enter it in ${nexus('Sign-in code')} and choose ${nexus('Verify code')}. The same email has a magic link, which signs you in too.`,
      ]) + p(`Typed the wrong address? Choose ${nexus('Use a different email')}. No email? See ${page('faq', 'sign-in-code', 'I didn’t receive a sign-in code')}.`),
    },
    {
      id: 'open-app',
      title: 'Open the HealthyPhases app',
      body: p(`In Nexus, open ${nexus('Apps')} in the sidebar and choose ${nexus('HealthyPhases')}. The app opens on ${go('#/overview', 'Overview')}.`)
        + p(`Its own sidebar lists the sections, one per step of the work, with ${ui('Help')} at the bottom. On a narrow screen the sidebar becomes a bar across the top. Every page has its own link: if Nexus reloads the app, it comes back to the page you had open.`),
    },
    {
      id: 'workflow',
      title: 'The four steps',
      body: numbered([
        `<strong>Collect papers.</strong> Find papers on PubMed and download them in ${page('library', '', 'Library')}, or upload your own PDFs, and gather them in a ${page('collections', '', 'collection')}.`,
        `<strong>Prepare prompts.</strong> Write or edit the instructions that pull findings out of each part of a paper, and try them on a few chunks first: ${page('prompts', '', 'Prompts')}.`,
        `<strong>Run.</strong> Queue a run of your prompts and a model on a collection, and follow it until it finishes: ${page('runs', '', 'Runs')}.`,
        `<strong>Explore.</strong> Open a paper to read what was found in it, chunk by chunk, in ${page('results', '', 'Results')}, or look for a finding across every paper in ${page('search', '', 'Search')}.`,
      ]) + p(`Then, for the “If X, then Y.” statements of a collection, ${page('terms', '', 'Terms')} groups their halves into candidate terms for an expert to read.`)
        + p(`New words on the way are in the ${page('glossary', '', 'Glossary')}. ${page('assistant', '', 'The Assistant')} can do many of these steps for you.`),
    },
  ],
};

const overview = {
  id: 'overview',
  title: 'Overview',
  section: 'overview',
  lede: 'The workflow in four steps, with live counts and a way into each.',
  entries: [
    {
      id: 'steps',
      title: 'The four steps',
      body: p(`Each card is one step, with counts read when you open the page: papers in the library, saved PubMed searches and collections; prompts and their versions; runs queued or running, and those that succeeded or failed among the 100 latest; and the prompts, models and folders that Search has findings for.`)
        + p(`Its buttons lead to the sections that do the step: ${ui('Search PubMed')}, ${ui('Browse the library')}, ${ui('Manage collections')}, ${ui('Open the prompt library')}, ${ui('Write a new prompt')}, ${ui('Start a run')} and ${ui('Follow runs')}. The run step also shows the latest run and its status.`)
        + p('A dash instead of a number means that count could not be read; the message at the top says why. The other counts still show.'),
    },
    {
      id: 'quick-search',
      title: 'Quick search',
      body: p(`The box in the last step opens ${page('search', '', 'Search')} with your words, searching findings by meaning.`),
    },
    {
      id: 'ask',
      title: 'Ask the Assistant',
      body: p(`The ${ui('Ask the Assistant')} card says how to open the Assistant and gives example requests. See ${page('assistant', '', 'The Assistant')}.`),
    },
  ],
};

const library = {
  id: 'library',
  title: 'Library',
  section: 'library',
  lede: 'PubMed papers: search, download and add citation data. Each tab has its part below.',
  entries: [
    {
      id: 'papers',
      title: 'Papers',
      body: p(`${ui('Papers')} lists every paper of your saved searches and full ingestions, once each. By default it shows ${ui('Downloaded papers')}; ${ui('Papers to show')} also offers ${ui('All discovered records')} and ${ui('Not downloaded')}.`)
        + p(`Narrow the list with ${ui('Search your library')} (title, author, journal, PMID or DOI), ${ui('Saved search')}, the ingestion dates (whole days, in UTC), ${ui('Sort by')} and ${ui('Papers per page')}, then choose ${ui('Apply filters')}. ${ui('Clear filters')} shows everything again. When OpenAlex is enabled there are filters on its status, citations, topic and institution too.`)
        + list([
          `A title opens the paper on PubMed. ${ui('Files')} lists the PDF versions downloaded.`,
          `A downloaded paper has ${ui('Add to collection')}.`,
          `Once a run has read the paper, ${ui('Open results')} opens its page in ${page('results', 'paper', 'Results')}.`,
        ]),
    },
    {
      id: 'search',
      title: 'Search PubMed',
      body: p(`Type a query in ${ui('PubMed query')}, in PubMed’s own syntax (for example <code>solitude AND mental health</code>). Set ${ui('Published from')}, ${ui('Published until')} and ${ui('Sort results')} if you need to, then choose ${ui('Search')}.`)
        + p(`Searches use PubMed Central (PMC) papers only, because only these papers can give a PDF. There is no limit on results. The ${ui('Results')} card shows the number of PMC matches and previews the first 100. ${ui('Show more')} adds the next 100 to the same saved search, up to 1,000.`)
        + p(`Searching saves the search and its paper records. Nothing is downloaded yet. After the preview:`)
        + list([
          `${ui('Ingest previewed papers')} downloads the PDFs of the papers shown, as one request in ${page('library', 'downloads', 'Downloads')}.`,
          `${ui('Ingest all matching papers')} downloads every paper the search matches, beyond the preview, in batches. It asks first.`,
          `${ui('Add search to a collection')} adds the whole search to a ${term('collection')}. Papers it downloads later join the collection too.`,
          `To repeat a search every day or every week, give a collection a ${page('collections', 'schedules', 'schedule')}.`,
          `${ui('Browse downloaded papers')} opens ${ui('Papers')} on this search only.`,
        ])
        + p(`${ui('Previous searches')} opens any saved search again. Only papers with a PubMed Central record can be downloaded; the others say ${ui('No PMC record')}. Downloading stores a paper’s PDF. A run then reads it: see ${term('ingested')}.`),
    },
    {
      id: 'downloads',
      title: 'Downloads',
      body: list([
        `${ui('Ingestion requests')} are downloads of previewed papers, with how many PDFs are published out of those requested, and each paper’s outcome. A failed or partial request has ${ui('Retry remaining')}.`,
        `${ui('Full ingestions')} download every match of a search in batches, with their progress. An interrupted one has ${ui('Resume')}, and ${ui('View papers')} opens what it found in ${ui('Papers')}.`,
      ]) + p(`Downloads start when the ${term('orchestrator')} is free, and this tab refreshes every 10 seconds while it is open.`),
    },
    {
      id: 'enrichment',
      title: 'Enrichment',
      body: p(`This tab shows only when OpenAlex is enabled. ${ui('Enrich a saved search')} adds citations, topics, affiliations, references and open-access locations from OpenAlex to every record of a search, with or without a PDF. ${ui('Queue enrichment')} asks first; tick ${ui('Refresh recent matches too')} to check recent matches again.`)
        + p(`${ui('Enrichment requests')} shows the progress and refreshes every 10 seconds. A failed request has ${ui('Resume')}, which keeps the papers already done. Papers a search finds later need another request.`)
        + p(`Enriched papers have an OpenAlex button in ${ui('Papers')} that opens the details.`),
    },
  ],
};

const collections = {
  id: 'collections',
  title: 'Collections',
  section: 'collections',
  lede: 'A collection is the set of papers that runs and searches work on.',
  entries: [
    {
      id: 'create',
      title: 'Create a collection',
      body: p(`Choose ${ui('New collection')}, fill in ${ui('Collection name')} and, if you like, a description, add papers, then choose ${ui('Create collection')}. Until then, what you add waits on the page. On a saved collection every addition is saved straight away, and ${ui('Save name and description')} renames it.`)
        + p(`A collection you create is yours: only you change it. See ${page('collections', 'owners', 'Yours, shared and others’ collections')}.`),
    },
    {
      id: 'owners',
      title: 'Yours, shared and others’ collections',
      body: p(`Every collection has an ${term('owner')}: whoever created it. The list shows ${ui('Your collections')} at first; in ${ui('Show')}, choose ${ui('Everyone’s')} to see ${ui('Everyone’s collections')}, then ${ui('Mine')} to go back. Each row ends with its owner: ${ui('You')}, the owner’s name, or ${ui('Shared')}.`)
        + list([
          '<strong>Yours:</strong> only you rename it, describe it, add or remove papers, upload PDFs into it or archive it.',
          `<strong>Someone else’s:</strong> it opens read-only, and the line under its name says whose it is. You can still ${ui('Run on this collection')}, open ${ui('Results of this collection')} and ${ui('Search this collection')}. To gather the same papers your way, create a collection of your own.`,
          `<strong>${term('shared', 'Shared')}:</strong> collections made before collections had owners. Everyone can still change them.`,
        ])
        + p(`${ui('Add to collection')} in the Library offers only collections you can change, and ${ui('Upload PDFs to a folder')} leaves out the upload folders of collections you can’t change.`),
    },
    {
      id: 'add-papers',
      title: 'Add papers',
      body: p(`${ui('Add papers')} offers four ways, and a collection can mix them:`)
        + list([
          `<strong>Your own PDFs:</strong> choose the files (up to 25 MiB each) and then ${ui('Upload PDFs')}. They join as one member, ${ui('PDFs uploaded into this collection')}.`,
          `<strong>A saved PubMed search:</strong> pick it in ${ui('PubMed search')} and choose ${ui('Add search')}. The search stays live: papers it downloads later join on their own. Only downloaded papers count.`,
          `<strong>A storage folder:</strong> pick it in ${ui('Storage folder')} and choose ${ui('Add folder')}. A folder includes its subfolders.`,
          `<strong>Papers from the library:</strong> type a title, PMID or file name in ${ui('From the library')}, choose ${ui('Find')}, then ${ui('Add')} beside a paper.`,
        ])
        + p(`From ${page('library', 'papers', 'Library')}, ${ui('Add to collection')} on a paper and ${ui('Add search to a collection')} do the same. Adding papers does not start a run: see ${page('collections', 'run', 'Run on this collection')}.`),
    },
    {
      id: 'members',
      title: 'Members',
      body: p(`${ui('Members')} lists what you added, with its type and how many papers it brings. A paper that several members include is counted once.`)
        + p(`${ui('Remove')} takes a member out after asking. Its papers leave the collection unless another member includes them. Nothing is deleted from storage or the library, and queued runs keep their papers.`),
    },
    {
      id: 'papers',
      title: 'Papers and their states',
      body: p(`${ui('Papers')} lists every paper of the collection once, with where it is stored and its state:`)
        + list([
          `${ui('Not ingested yet')}: no run has read it so far.`,
          `${ui('Ingested')}: a run has read its text and cut it into ${term('chunk', 'chunks')}, but no findings are stored for it.`,
          `${ui('Has results')}: findings are stored for it, and their number is shown.`,
        ])
        + p(`An ingested paper’s name opens its page in ${page('results', 'paper', 'Results')}. ${ui('Refresh')} reads the list again. Why a paper stays not ingested: ${page('faq', 'not-ingested', 'see the FAQ')}.`),
    },
    {
      id: 'schedules',
      title: 'Schedules',
      body: p(`A schedule grows the collection from a PubMed search. Each run, ${ui('Every day')} or ${ui('Every week')}, searches PubMed Central for the query with no limit on results, adds the papers the collection does not have yet, downloads their PDFs, then runs the pipeline on the collection when there is new work: new papers, a changed process, or no completed scheduled run yet. A paper with no PDF is tried again 30 days after its last attempt, not at each run.`)
        + p(`${ui('Schedules')} lists each schedule with its search and dates, its frequency, its process (the chunker, each prompt with its version, and the model), whether it is on, its next run, and its last run: the PubMed Central matches, the papers added, the downloads queued, the papers waiting for retry and a link to its ${ui('Pipeline run')}. An error shows in plain words under its status; the next run still happens.`)
        + p('A run stops when less than 5 GB of disk space is free: before its downloads, and again before its pipeline run, which needs about 38 MB for each new paper. A run whose PubMed search or PDF downloads have not ended 24 hours after its start stops with an error, so that it does not hold back the other schedules.')
        + p(`To add one, fill in ${ui('Add a schedule')}:`)
        + list([
          `${ui('PubMed query')} and, if you like, ${ui('Published from')} and ${ui('Published until')}. ${ui('Count papers')} says how many PubMed Central papers the search finds now. Above 1,000 papers, a warning shows and you must check ${ui('I accept')} to add the schedule.`,
          `${ui('Frequency')}, the ${ui('Chunker')}, one or more ${ui('Prompts')} and the ${ui('Model')} (only the models available here).`,
        ])
        + p(`Then choose ${ui('Add schedule')}. Its first run starts at once. The schedule keeps the prompt versions you chose (it pins them): a new version of a prompt does not change it until you edit the schedule.`)
        + p(`On each row, ${ui('Turn off')} stops its runs and ${ui('Turn on')} starts them again. ${ui('Edit')} changes the frequency and the process; the search stays as it is, so to search for something else, delete the schedule and add a new one. When you change the chunker, the prompts or the model, a warning says that the next run processes all papers of the collection with the new settings, which can cost model time and money. If the model of the schedule is not available here any more, it stays selected and marked, and its pipeline runs fail until you choose another one. ${ui('Save schedule')} keeps the change and ${ui('Cancel edit')} drops it. ${ui('Delete')} asks first, then removes the schedule; the collection keeps the saved search, its papers and their results.`)
        + p('Only who can change the collection adds, edits, turns on or off and deletes its schedules. Everyone else sees them read-only.'),
    },
    {
      id: 'run',
      title: 'Run on this collection',
      body: p(`${ui('Run on this collection')} opens ${page('runs', 'new-run', 'Runs → New run')} with the collection chosen. The run covers the collection’s papers as they are when you submit it.`),
    },
    {
      id: 'results',
      title: 'Results of this collection',
      body: p(`${ui('Results of this collection')} opens ${page('results', 'filters', 'Results')} with only this collection’s papers listed.`),
    },
    {
      id: 'search',
      title: 'Search this collection',
      body: p(`${ui('Search this collection')} opens ${page('search', '', 'Search')} limited to this collection’s papers.`),
    },
    {
      id: 'archive',
      title: 'Archive collection',
      body: p(`${ui('Archive collection')} asks first, then takes the collection off this list, off new runs and off search filters. Its papers, storage folders and queued runs are kept. Only who can change the collection can archive it.`),
    },
  ],
};

const prompts = {
  id: 'prompts',
  title: 'Prompts',
  section: 'prompts',
  lede: 'A prompt tells the model what to extract from each chunk of a paper. Every saved change is a new version.',
  entries: [
    {
      id: 'library',
      title: 'The prompt library',
      body: p(`The ${ui('Prompt library')} lists prompt versions, with their owner after the output format. Versions share their prompt’s name; when there are several, a short code tells them apart. ${ui('Find a prompt')} filters by name, and ${ui('New prompt')} opens an empty editor.`)
        + p(`It lists your own prompts at first. In ${ui('Show')}, choose ${ui('Everyone’s')} for every prompt, the built-in ones included: see ${page('prompts', 'owners', 'Yours, shared and others’ prompts')}.`),
    },
    {
      id: 'owners',
      title: 'Yours, shared and others’ prompts',
      body: p(`A prompt, with all its versions, belongs to whoever created its name: its ${term('owner')}. Each prompt in the library ends with ${ui('You')}, the owner’s name, or ${ui('Shared')}. ${ui('Show')} switches between ${ui('Mine')} and ${ui('Everyone’s')}.`)
        + list([
          '<strong>Yours:</strong> only you save new versions of it.',
          `<strong>Someone else’s, and ${term('shared', 'shared')} ones</strong> (the built-in prompts, and those from before prompts had owners): read-only. ${ui('Save as new version')} is disabled, and the line under the editor says why. Use ${ui('Duplicate prompt')} to get your own copy, then change that.`,
        ])
        + p(`Anyone can open any prompt, ${ui('Try it')}, ${ui('Compare with')} it and ${ui('Use in new run')}. Names are unique across everyone: a name someone else has, in any capitals, cannot be yours too.`),
    },
    {
      id: 'editor',
      title: 'The editor',
      body: list([
        `${ui('Prompt name')}: letters, digits, spaces, _ or -, starting with a letter or digit.`,
        `${ui('Output format')}: the shape of the answer, such as <code>results</code>, <code>effects</code> or <code>relations</code>. The line below the field shows what that format returns.`,
        `${ui('Prompt text')}: the instructions, with <code>{chunk_text}</code> where the text of each chunk goes. Text without it cannot be saved or tried.`,
      ]),
    },
    {
      id: 'built-in',
      title: 'Built in',
      body: p(`The prompts that come with the app are marked ${ui('Built in')} in ${page('prompts', 'versions', 'Versions')}. They are ${term('shared', 'shared')}, so they are read-only: to change one, open it, use ${ui('Duplicate prompt')}, and save your copy under its new name. The built-in text stays as it is.`),
    },
    {
      id: 'save',
      title: 'Save as new version',
      body: p(`${ui('Save as new version')} saves the text as a new version of the prompt. The version it was edited from stays, with its results, for the runs that used it. Saving text that is already saved gives back that same version.`)
        + p('The saved version is selected for your next run, in place of the one it was edited from.')
        + p(`Only the prompt’s owner saves new versions. Under a new name, saving creates a prompt of your own. Disabled? See ${page('faq', 'cannot-save-version', 'Why can’t I save a new version of this prompt?')}`),
    },
    {
      id: 'duplicate',
      title: 'Duplicate prompt',
      body: p(`${ui('Duplicate prompt')} starts a new prompt from the open one, named the same with “copy” added (and a number when that name is taken). Change the name and the text, then save it: the copy is yours. It works on every prompt, and it is how you change a shared prompt or someone else’s.`),
    },
    {
      id: 'use',
      title: 'Use in new run',
      body: p(`${ui('Use in new run')} opens ${page('runs', 'new-run', 'New run')} with this version selected. It needs a saved version: after editing, save first.`),
    },
    {
      id: 'try-it',
      title: 'Try it',
      body: p(`${ui('Try it')} runs the text in the editor, saved or not, on a few chunks of an ingested paper and shows what each chunk gives. Nothing is saved.`)
        + numbered([
          `Choose the ${ui('Chunker')} and the ${ui('Model')}.`,
          `Pick a paper under ${ui('Find an ingested paper')}.`,
          `Pick up to 10 ${ui('Chunks')}, or leave them unpicked to try the first few (${ui('If none is picked, try the first')}).`,
          `Choose ${ui('Try it')}. It can take a minute.`,
        ])
        + p(`Each chunk shows its findings, or the error and the ${ui('Raw output')}. Liked the result? ${ui('Save as new version')} and ${ui('Use in new run')} are right there.`),
    },
    {
      id: 'compare-with',
      title: 'Compare with',
      body: p(`${ui('Compare with')} picks a saved version to show beside each tried chunk: what that version stored for the same chunk, with the same model, in earlier runs. A chunk it never ran on with that model says so. By default it is the version the editor was opened from; ${ui('Nothing')} turns the comparison off.`),
    },
    {
      id: 'versions',
      title: 'Versions',
      body: p(`${ui('Versions')} lists every text saved under the prompt’s name, newest first: when it was ${ui('First seen')} (${ui('Built in')} for those that came with the app), what it was ${ui('Used by')}, and its ${ui('Items')} per model.`)
        + p(`${ui('Open')} edits from a version, ${ui('Use in new run')} selects it for a run, and ${ui('Compare')} shows what changed between it and the editor. Below, pick any two in ${ui('From')} and ${ui('To')}, including ${ui('Text in the editor')}, to see the line diff: added lines are highlighted, removed lines struck through.`),
    },
  ],
};

const runs = {
  id: 'runs',
  title: 'Runs',
  section: 'runs',
  lede: 'A run sends every chunk of the chosen papers through each chosen prompt with a model.',
  entries: [
    {
      id: 'requests',
      title: 'Requests',
      body: p(`${ui('Requests')} lists the 100 latest runs with their papers, status, prompts, model and who requested them (${ui('Requested by')}); ${ui('Status')} filters them. The list refreshes every 10 seconds while it is open.`),
    },
    {
      id: 'requested-by',
      title: 'Your runs and everyone’s',
      body: p(`Every run records who requested it, from the app or through the Assistant. ${ui('Requests')} shows your own runs at first: in ${ui('Show')}, choose ${ui('Everyone’s')} for everyone’s 100 latest, and ${ui('Mine')} to go back. ${ui('Requested by')} says ${ui('You')}, or the person’s name. A run queued by a script shows the label the script gave, and a dash means a run that names nobody: one from before runs recorded who requested them, or a script that gave no label.`)
        + p('Anyone can open any run and its results, and run again with the same choices.'),
    },
    {
      id: 'statuses',
      title: 'Statuses',
      body: list([
        `${ui('pending')}: queued. The ${term('orchestrator')} looks for queued runs every 30 seconds and starts each one it finds.`,
        `${ui('running')}: the run is reading papers and sending chunks to the model.`,
        `${ui('succeeded')}: every step finished. Some chunks may still have failed: the run’s page counts them.`,
        `${ui('failed')}: the run stopped. Its page says why. What it finished before stopping is kept.`,
      ]) + p(`More in ${page('faq', 'run-failed', 'A run failed, or is stuck as pending')}.`),
    },
    {
      id: 'new-run',
      title: 'New run',
      body: numbered([
        `${ui('1. Choose papers')}: in ${ui('Paper source')}, choose a ${ui('Collection')}, ${ui('Storage folders')} or a downloaded ${ui('PubMed search')}. ${ui('Documents in this selection')} previews the papers. Folders can be kept as a collection with ${ui('Save as collection')}.`,
        `${ui('2. Configure extraction')}: choose the ${ui('Prompts')} (all are selected at first), the ${ui('Model')} and the ${ui('Chunker')}.`,
        `Choose ${ui('Request run')}, then ${ui('Follow this run')}.`,
      ]) + p('A run on a collection or a PubMed search keeps exactly the papers it had when you submitted it. Work already done, the same chunk with the same prompt version and model, is skipped, so running again costs only what is new or failed.'),
    },
    {
      id: 'saved-configurations',
      title: 'Saved configurations',
      body: p(`In ${ui('New run')}, name your choices and choose ${ui('Save configuration')} to keep them (a PubMed search source cannot be saved). Under ${ui('Saved configurations')}, ${ui('Load into the form')} brings them back to change them, and ${ui('Run saved configuration')} queues them as they are, after asking. On a collection it takes the collection’s papers as they are then.`)
        + p(`A configuration you save is yours, and none can be changed once saved. The list shows yours at first; ${ui('Show')} → ${ui('Everyone’s')} lists everyone’s, each with its owner. Anyone can load or run any of them.`),
    },
    {
      id: 'run-page',
      title: 'A run’s page',
      body: p('Opening a run shows its papers, status and times, its prompts, model and chunker, and what it did: chunks that succeeded, failed, or were skipped because they were already done. A failed run shows its error. The page refreshes every 10 seconds.')
        + list([
          `${ui('Papers in this run')} opens ${page('results', 'filters', 'Results')} on the papers the run covered.`,
          `${ui('Open the collection')} opens the collection it ran on.`,
          `${ui('Search with this run\'s prompts and model')} opens Search on what it found, once it has succeeded.`,
        ]),
    },
    {
      id: 'term-clustering',
      title: 'Term clustering runs',
      body: p(`${ui('Term clustering runs')}, under the run requests, lists the 20 latest term clustering runs started from ${page('terms', 'start-a-run', 'Terms → Start a clustering run')}: the collection, the status, the ${ui('Smallest cluster size')}, the estimate (cost and distinct halves) and who requested it. ${ui('Show')} applies to this list too. A run that succeeded links to its clusters in Terms; a failed run shows its error.`)
        + p('The statuses are those of the other runs. One term clustering run works at a time. A run that has no end status 2 hours after its start no longer stops a new one.'),
    },
  ],
};

const results = {
  id: 'results',
  title: 'Results',
  section: 'results',
  lede: 'Every ingested paper, and for each one what every prompt version and model found in it.',
  entries: [
    {
      id: 'filters',
      title: 'Find papers',
      body: p(`The list shows each ingested paper with its chunks, ${ui('Extractions')} (failed ones in red) and findings. Narrow it with ${ui('Paper')} (title, PMID, file name or folder), ${ui('Collection')}, ${ui('Results')} (${ui('With results')} or ${ui('Without results')}), ${ui('Prompt')}, ${ui('Model')} and ${ui('Sort by')}, then choose ${ui('Show papers')}. With a prompt or model chosen, only the papers it ran on are listed, and the counts cover it alone.`)
        + p(`Coming from a run’s ${ui('Papers in this run')}, the list shows that run’s papers; ${ui('Show every paper')} lifts it. ${ui('Clear filters')} starts again.`),
    },
    {
      id: 'paper',
      title: 'A paper’s page',
      body: p(`A paper’s page starts with its record: authors and journal, PMID and DOI links, its source file, when it was ingested, its chunks, and OpenAlex data when there is some. ${ui('Back to the papers')} returns to the list as you left it.`),
    },
    {
      id: 'what-ran',
      title: 'What ran on this paper',
      body: p(`${ui('What ran on this paper')} lists each prompt version and model that ran on it, with the ${ui('Chunks read')} (and failed), the ${ui('Items found')} and the runs. ${ui('Runs that included it')} links to each run.`),
    },
    {
      id: 'by-chunk',
      title: 'Results chunk by chunk',
      body: p(`Under ${ui('Results')}, choose one ${ui('Prompt version and model')}. Its findings are listed chunk by chunk, in reading order, and ${ui('Show the chunk')} shows the text each came from. A chunk that failed shows the error and ${ui('What the model returned')}. Long lists show the first 200 findings; ${ui('Show all')} shows the rest.`),
    },
    {
      id: 'compare',
      title: 'Compare two versions or models',
      body: p(`${ui('Compare two versions or models')} puts two of them side by side, chunk by chunk: pick ${ui('First')} and ${ui('Second')}. A finding both made is marked ${ui('Also found by the other')}, and the line on top counts what each found alone.`),
    },
    {
      id: 'downloads',
      title: 'Downloads',
      body: list([
        `${ui('Download PDF')}: the paper itself.`,
        `${ui('Download all results (CSV)')}: every finding stored for this paper.`,
        `${ui('Download these results (CSV)')}: only those of the chosen prompt version and model.`,
      ]),
    },
  ],
};

const terms = {
  id: 'terms',
  title: 'Terms',
  section: 'terms',
  lede: 'The term clusters of a collection: which “If X, then Y.” halves group together, the papers behind each group, how the groups relate, and which groups experts make terms.',
  entries: [
    {
      id: 'runs',
      title: 'Choose a run',
      body: p(`A term clustering run reads the conditional statements (“If X, then Y.”) of one collection, made by one model and one prompt version. It cuts each statement into its X and its Y (its two halves) and groups the halves that mean nearly the same thing. A group is a ${term('cluster', 'cluster')}: a candidate for an ontology term.`)
        + p(`${ui('Run')} lists every run, newest first, with its collection, its date and its number of clusters. Terms opens on the latest run that succeeded. The line under it gives the statements, papers, halves and clusters of the run. A run that is still running or that failed has no clusters to show.`)
        + p(`The tabs show the run in seven ways: ${ui('Overview')}, ${ui('Map')}, ${ui('Clusters')}, ${ui('Relations')}, ${ui('Noise')}, ${ui('Baseline')} and ${ui('About this run')}. Each tab and each cluster has its own link.`),
    },
    {
      id: 'start-a-run',
      title: 'Start a clustering run',
      body: numbered([
        `Choose ${ui('Start a clustering run')}, next to ${ui('Run')}. The form opens on the collection of the run you have open.`,
        `Choose the ${ui('Collection')} and the ${ui('Smallest cluster size')} (40 at first). A group of fewer halves stays noise: a smaller size gives more, smaller clusters.`,
        `Choose ${ui('Show the estimate')}. It reads the whole collection, which can take a minute, and shows the papers, the statements in the “If X, then Y.” form, the distinct halves, the new halves to embed and their cost, and the memory and disk the run needs next to what the server has free.`,
        `Choose ${ui('Start the run')}. The run is queued: ${ui('Follow it in Runs')} shows its status under ${page('runs', 'term-clustering', 'Runs → Term clustering runs')}.`,
      ])
        + p(`The run uses the statements of the current version of the conditional statement prompt, from the default model. It takes about half an hour for a collection of 250 papers. When it succeeds, ${ui('Run')} offers it, and ${ui('Open the run')} opens it. A change of collection or size asks for a new estimate.`)
        + p(`${ui('Start the run')} stays off, and the form says why, when:`)
        + list([
          'the collection has no statements in the “If X, then Y.” form yet, or too few: run the conditional statement prompt on it first;',
          'another term clustering run is queued or running: one runs at a time, so wait for it to end;',
          'the new halves would cost more than USD 20: choose a smaller collection, or ask an administrator;',
          'the server has too little free memory or disk now: try again later, or tell an administrator.',
        ])
        + p(`The same collection, statements and settings never make a second run. If that run is queued or running, the form says so and links to Runs; if it has succeeded, ${ui('Open the run')} opens it. Any member can start a run on any collection that is not archived.`),
    },
    {
      id: 'overview',
      title: 'Overview',
      body: p(`${ui('Islands, not fog')} gives the counts: statements and papers, distinct halves, half clusters and the share of halves in a cluster. The rest are ${term('noise', 'noise')}: the clusters do not take every half by force.`)
        + list([
          `${ui('Papers per cluster')} counts the clusters supported by one paper, two, three to five, and six or more, for the halves and for the whole statements. A cluster from one paper is often one author’s wording; many papers make a stronger term.`,
          `${ui('Cluster sizes')} draws the size of each cluster, from the largest: a few large ones, then a long tail.`,
        ])
        + p('Point to a bar or a line to see its numbers. Each chart has its numbers as a table under it.'),
    },
    {
      id: 'map',
      title: 'Map',
      body: p(`${ui('Map')} puts every half on a plane: halves close in meaning are close on the map. A point’s colour is the number of papers behind its cluster, from light (one paper) to dark (21 or more); grey points are noise. ${ui('Points')} switches between ${ui('Halves')} and ${ui('Statements')} (the baseline).`)
        + list([
          'Point to a point to see its cluster, its size and its papers, with the cluster drawn on top.',
          'Click a point to open its cluster.',
          `Scroll, or press + and −, to zoom. Drag, or use the arrow keys, to move. ${ui('Reset view')} or 0 shows the whole map again.`,
        ])
        + p(`The map is a picture: the distances in it are approximate. ${ui('Clusters')} has the same clusters as a table.`),
    },
    {
      id: 'clusters',
      title: 'The cluster table',
      body: p(`${ui('Clusters')} lists the clusters with their ${ui('Size')} (halves), ${ui('Statements')}, ${ui('Papers')}, ${ui('Kind')}, ${ui('Stability')}, the cluster they merge into and the experts’ ${ui('Decision')}. Click a column name to sort by it; click it again to reverse the order. Each row shows the cluster’s top keywords and its most central half.`)
        + p(`Find clusters by words, keywords or number, keep one ${ui('Kind')}, or ${ui('Show')} the tree parents: groups of clusters whose centres are close. A cluster’s name opens its page.`)
        + p(`${ui('Decision')} shows the current decision of each expert: the value, with the number of experts when more than one chose it, and ${ui('You')} with your own value when experts disagree. In the filter, choose ${ui('No decision yet')}, ${ui('Not decided by you')}, a value (a cluster matches when at least one expert chose it) or ${ui('Experts disagree')}.`)
        + p(`${ui('Download decisions (CSV)')} downloads the current decisions of the run: one row for each decision of each expert, with the cluster’s number, name, keywords and central members, the decision, the cluster to merge into, the label, the definition, the comment, the expert and the time. See ${page('terms', 'decisions', 'Decide on a cluster')}.`),
    },
    {
      id: 'cluster-page',
      title: 'A cluster’s page',
      body: p('A cluster’s page has what an expert needs to decide whether it is a term:')
        + list([
          'Its keywords, size, statements, papers and chunks.',
          `Its ${ui('Kind')}: ${ui('Domain')}, ${ui('Method')} (words about how a study was done) or ${ui('Measurement')} (words about scales and scores). It is a word-list flag, for review only.`,
          `Its ${ui('Stability')}: the share of its halves that two other random seeds keep together.`,
          `${ui('Merge candidates')}: clusters whose centres are very close (cosine 0.90 or more), and ${ui('Tree parents')}: larger groups above it. Both come from geometry only; they are proposals.`,
          `${ui('Central members')}: the halves nearest its centre, the best examples of what it means.`,
          `${ui('Relations')}: the clusters its halves link to through statements, “then →” for the Y of its X and “← if” the other way.`,
          `${ui('Members')}: its halves, most papers first, with how often each is an X and a Y. ${ui('Statements')} next to a half lists the statements that use it.`,
          `${ui('Papers')}: the papers behind it. ${ui('Show its statements')} keeps that paper’s statements; ${ui('Show every paper')} shows them all again. ${ui('Open paper')} opens the paper in Results.`,
          `${ui('Decision')}: your decision on the cluster, and the decisions of the other experts. See ${page('terms', 'decisions', 'Decide on a cluster')}.`,
        ])
        + p(`Under ${ui('Statements')}, each statement shows its X and its Y. The half in this cluster is marked; the other half links to its own cluster, or says noise. The paper’s title opens the paper in ${page('results', 'by-chunk', 'Results')} at the chunk the statement came from, with the statement marked.`),
    },
    {
      id: 'decisions',
      title: 'Decide on a cluster',
      body: p(`On the page of a half cluster or a tree parent, ${ui('Decision')} records whether the cluster must become an ontology term. Any member can decide. Each expert has one current decision on a cluster: the latest one saved.`)
        + numbered([
          `In ${ui('Your decision')}, choose ${ui('Term')}, ${ui('Not a term')}, ${ui('Merge into another cluster')} (the same term as another cluster) or ${ui('Unsure')}. For a merge, choose the cluster in ${ui('Merge into')}: the merge candidates come first.`,
          `Write a ${ui('Label')} (the name of the term, 200 characters at most), a ${ui('Definition')} and a ${ui('Comment')}. All three are optional.`,
          `Choose ${ui('Save decision')}. The decision shows under ${ui('Decisions of all experts')}, and stays after a reload.`,
        ])
        + p(`The form opens with your current decision. A new decision replaces it as your current one; the earlier ones stay under ${ui('History')}, with their time. The history shows the latest 100 decisions. Decisions belong to their run: a new run of the same collection has its own clusters, and starts with no decisions. The clusters of the baseline take no decision.`)
        + p(`To use the decisions outside the app, choose ${ui('Download decisions (CSV)')} in ${page('terms', 'clusters', 'the cluster table')}. The decisions are not sent to an ontology tool.`),
    },
    {
      id: 'relations',
      title: 'Relations',
      body: p(`A statement “If X, then Y.” links the cluster of X to the cluster of Y. ${ui('Relations')} lists these links, strongest first: by papers, then by statements. ${ui('At least')} keeps the links with that many papers (2 at first); ${ui('Show links within one cluster')} adds the links whose X and Y are in the same cluster.`)
        + p(`${ui('Statements')} on a row lists the statements behind the link, each with its paper and chunk.`),
    },
    {
      id: 'noise',
      title: 'Noise',
      body: p(`${ui('Noise sample')} shows halves that no cluster took, picked at random. Noise means “no term applies yet”, not an error: a half said in few papers, or in words no other paper uses. Read it to see what the clusters leave out. ${ui('Another sample')} picks others; ${ui('Statements')} lists the statements of a half.`),
    },
    {
      id: 'baseline',
      title: 'Baseline',
      body: p(`The run also clusters the whole statements, with the vectors that Search uses. ${ui('Whole-statement baseline')} puts its numbers next to those of the halves: clusters, clustered share, sizes, papers per cluster and stability. Whole statements mix the X and the Y, so they cannot show how terms relate; the halves can.`)
        + p('When the statements had too few vectors, the baseline is not made, and the page says why.'),
    },
    {
      id: 'about',
      title: 'About this run',
      body: p(`${ui('About this run')} gives where the run comes from: its collection, model, prompt version and chunker, the DuckLake snapshot it read, who requested it, when it ran and what its embedding cost. ${ui('What it read')} counts the papers, chunks, statements and halves; ${ui('Parameters')} lists every setting of the clustering.`)
        + p(`${ui('Limits')} says how to read the result: the size of a cluster counts repeated wording, papers are the real support, and merges, the tree and the kind are proposals for review.`),
    },
  ],
};

const search = {
  id: 'search',
  title: 'Search',
  section: 'search',
  lede: 'Find which papers state a finding, and where in them.',
  entries: [
    {
      id: 'modes',
      title: 'By meaning, by keyword or by effect',
      body: list([
        `${ui('Semantic')} finds findings that mean something close to your words, best first, each with a score. ${ui('Minimum score')} under ${ui('Filters')} drops weak matches.`,
        `${ui('Keyword')} finds the words themselves. Put quotes around an exact word or phrase.`,
        `${ui('Effects')} searches the relations that relation prompts extract: who or what (${ui('From / subject')}) increases, decreases or has no effect on what (${ui('Target process (optional)')}), for which ${ui('Participant')}, in which ${ui('Direction')}. Leave them blank to browse every effect.`,
      ]) + p('Search covers the findings of runs that have finished.'),
    },
    {
      id: 'filters',
      title: 'Filters',
      body: p(`Open ${ui('Filters')} to limit a search by prompt (by name, so every version of it), by model (${ui('All models')} by default), by ${ui('Collection')} or by ${ui('Source folders')} (subfolders included; ${ui('All folders')} clears them). ${ui('Batch size')} sets how many matches come at a time.`),
    },
    {
      id: 'matches',
      title: 'Each match',
      body: p(`A match shows the finding, its prompt, model and paper, and the chunk it came from. ${ui('Show source chunk')} shows that chunk with your words highlighted, and ${ui('View extraction prompt')} the prompt text that produced it, with ${ui('Open this prompt version')}.`)
        + p(`${ui('Open paper')} opens the paper’s page in ${page('results', 'paper', 'Results')}; ${ui('Download paper')} downloads its PDF.`),
    },
    {
      id: 'export',
      title: 'Export all matches (CSV)',
      body: p(`${ui('Export all matches (CSV)')} downloads every match of the current search, not only those on screen.`),
    },
    {
      id: 'load-more',
      title: 'Load more',
      body: p(`Matches come in batches. More load as you scroll to the end, or with ${ui('Load more')}. A search reads its matches as they were when it started, so new results do not shuffle the list; search again to include them.`),
    },
  ],
};

const glossary = {
  id: 'glossary',
  title: 'Glossary',
  lede: 'The words this app uses, in plain terms, and where each one shows.',
  entries: [
    { id: 'paper', title: 'Paper', body: p(`One PDF. The same PDF stored in two places is one paper. Papers are listed in ${go('#/results', 'Results')} and in a collection’s ${page('collections', 'papers', 'Papers')}.`) },
    { id: 'ingested', title: 'Ingested', body: p(`A run has read the paper’s PDF into text and cut it into chunks. Downloading a PubMed paper, uploading a PDF or adding a paper to a collection does not ingest it; the first run that includes it does. Shown in a collection’s ${page('collections', 'papers', 'Papers')}.`) },
    { id: 'chunk', title: 'Chunk', body: p(`A short passage of a paper’s text: what a prompt reads at a time. Every finding points back to its chunk, as on a ${page('results', 'by-chunk', 'paper’s page')}.`) },
    { id: 'chunker', title: 'Chunker', body: p(`The way a paper is cut into chunks, with its settings such as the size of each chunk. A paper can be cut by several chunkers; a run and a try each use one. Chosen in ${page('runs', 'new-run', 'New run')} and in ${page('prompts', 'try-it', 'Try it')}.`) },
    { id: 'prompt', title: 'Prompt', body: p(`The instructions that say what to extract from a chunk, with <code>{chunk_text}</code> where the chunk goes and an output format for the answer. Kept in ${page('prompts', 'editor', 'Prompts')}.`) },
    { id: 'prompt-version', title: 'Prompt version', body: p(`One saved text of a prompt. Saving changed text adds a version; findings stay with the version that produced them. Listed in ${page('prompts', 'versions', 'Versions')}.`) },
    { id: 'model', title: 'Model', body: p(`The service that reads each chunk with the prompt and answers with findings. You choose it for each run and each try. Findings are kept per model, so two models can be compared on the same paper in ${page('results', 'compare', 'Results')}.`) },
    { id: 'run', title: 'Run, run request', body: p(`A request to process papers with chosen prompt versions, a model and a chunker. It waits as pending, runs, and ends succeeded or failed. Followed in ${page('runs', 'requests', 'Runs')}.`) },
    { id: 'findings', title: 'Findings (items)', body: p(`What a prompt returned for a chunk: short claims, or relations such as “solitude decreases stress”. Each is kept with its chunk, paper, prompt version and model. Read them in ${go('#/results', 'Results')} and search them in ${go('#/search', 'Search')}.`) },
    { id: 'collection', title: 'Collection', body: p(`A named set of papers that runs and searches work on, built from uploads, saved PubMed searches, storage folders and library papers. Made in ${page('collections', 'create', 'Collections')}.`) },
    { id: 'collection-member', title: 'Collection member', body: p(`One thing added to a collection: uploaded PDFs, a saved search, a folder or a single paper. Each brings its papers. Listed in ${page('collections', 'members', 'Members')}.`) },
    { id: 'saved-search', title: 'Saved search', body: p(`A PubMed search with its query and dates, saved when you run it. It can be opened again, enriched and added to a collection. Made in ${page('library', 'search', 'Search PubMed')}.`) },
    { id: 'owner', title: 'Owner', body: p(`The person who created a prompt, a collection or a saved configuration. Only the owner saves new versions of their prompt and changes their collection; everyone can see, try, run and duplicate it. Lists show your own (${ui('Mine')}) at first. See ${page('prompts', 'owners', 'Prompts')} and ${page('collections', 'owners', 'Collections')}.`) },
    { id: 'shared', title: 'Shared', body: p(`An item with no owner: the built-in prompts, and everything made before items had owners. Shared prompts are read-only, so you change one by duplicating it; shared collections can be changed by everyone. Lists label them ${ui('Shared')} and show them under ${ui('Everyone’s')}.`) },
    { id: 'you', title: 'You', body: p(`What lists show in place of your name, for your own prompts, collections and configurations and for the runs you requested (${ui('Requested by')}).`) },
    { id: 'half', title: 'Half (X and Y)', body: p(`A conditional statement “If X, then Y.” has two halves: X, what comes first (the antecedent), and Y, what follows (the consequent). The same words in two statements are one half. Clustered in ${page('terms', 'runs', 'Terms')}.`) },
    { id: 'cluster', title: 'Cluster (term cluster)', body: p(`A group of halves that mean nearly the same thing, found by a term clustering run. It is a candidate for an ontology term, not a term: an expert decides. Read in ${page('terms', 'cluster-page', 'Terms')}.`) },
    { id: 'decision', title: 'Decision (on a cluster)', body: p(`What an expert says about a cluster: a term, not a term, the same term as another cluster, or unsure, with a label, a definition and a comment. Each expert’s latest decision is the current one. Made in ${page('terms', 'decisions', 'Terms')}.`) },
    { id: 'noise', title: 'Noise', body: p(`A half that no cluster took, because too few halves near it say the same thing. See ${page('terms', 'noise', 'Noise')}.`) },
    { id: 'orchestrator', title: 'Orchestrator', body: p(`The background service that carries out runs, downloads and enrichment. It picks up what you queue on its own; see ${page('runs', 'statuses', 'Statuses')}.`) },
  ],
};

const assistant = {
  id: 'assistant',
  title: 'The Assistant',
  lede: 'The Assistant knows this app. It looks things up and does things for you, and asks before anything that costs time or money.',
  entries: [
    {
      id: 'open',
      title: 'Open it',
      body: p(esc(ASSISTANT_HINT))
        + p('It opens in the Nexus pane on the right, beside the app.'),
    },
    {
      id: 'screen',
      title: 'It doesn’t see your screen',
      body: p('It is not told which page or item you have open. Name what you mean: “my Sleep collection”, “the latest Claims prompt”, “my last run”. When something is unclear, it asks.'),
    },
    {
      id: 'on-its-own',
      title: 'What it does on its own',
      body: p('It looks up your collections, saved searches, prompts and versions, runs, papers and their results, and searches the findings. When you ask, it also, without asking again:')
        + list([
          'searches PubMed, which saves the search and downloads nothing;',
          'creates a collection, renames it or changes its description, and adds papers to it (yours, or a shared one);',
          'saves a version of one of your prompts, duplicates any prompt into one of your own, and tries a prompt on up to 10 chunks of a paper;',
          'saves a run configuration.',
        ]),
    },
    {
      id: 'as-you',
      title: 'It acts as you',
      body: p(`What it creates is yours, as if you had made it in the app: collections, prompts, run configurations and the runs it queues. It follows your ${page('glossary', 'owner', 'owner')} rules: it cannot save a version of a shared prompt or of someone else’s, or change someone else’s collection. When it can’t, it says why and offers what you can do instead, such as duplicating the prompt into one of your own.`)
        + p('Ask it for “my collections” or “my runs” to see only yours, or for everyone’s.'),
    },
    {
      id: 'needs-yes',
      title: 'What needs your yes first',
      body: list([
        `queuing a ${page('runs', 'new-run', 'run')};`,
        `downloading PubMed papers, previewed or all matching (${page('library', 'search', 'Search PubMed')});`,
        `creating a ${page('collections', 'schedules', 'schedule on a collection')};`,
        `queuing ${page('library', 'enrichment', 'OpenAlex enrichment')}.`,
      ]) + p('For each, it first tells you what would happen and waits. It goes ahead only when your next message is a clear yes. If you change anything, it prepares the new version and asks again. An offer lapses after 10 minutes.'),
    },
    {
      id: 'cannot',
      title: 'What it can’t do',
      body: p('It cannot delete, archive or remove anything, turn a schedule off or edit it, or upload files. Do these yourself:')
        + list([
          `archive a collection: ${page('collections', 'archive', 'Archive collection')};`,
          `remove a member: ${ui('Remove')} in ${page('collections', 'members', 'Members')};`,
          `turn a schedule off, edit it or delete it: ${ui('Turn off')}, ${ui('Edit')} or ${ui('Delete')} in ${page('collections', 'schedules', 'a collection’s Schedules')};`,
          `upload your PDFs: ${ui('Upload PDFs')} in ${page('collections', 'add-papers', 'Add papers')}.`,
        ]),
    },
    {
      id: 'examples',
      title: 'Example requests',
      body: `<ul class="examples">${ASSISTANT_EXAMPLES.map((example) => `<li>“${esc(example)}”</li>`).join('')}</ul>`,
    },
    {
      id: 'changes',
      title: 'Seeing its changes',
      body: p('What it changes appears when you click back into the app: the open page reads its data again whenever the app regains focus.'),
    },
  ],
};

const faq = {
  id: 'faq',
  title: 'FAQ',
  lede: 'Answers to the questions people ask most, and what to do when something looks wrong.',
  entries: [
    {
      id: 'sign-in-code',
      title: 'I didn’t receive a sign-in code',
      body: list([
        'Check that you typed the address you were invited with. A code is sent only to an invited address.',
        'Look in your spam or junk folder.',
        `Wait a few minutes, then request a new code: choose ${nexus('Use a different email')}, enter the address again and choose ${nexus('Send sign-in code')}.`,
        'If still nothing comes, contact the person who invited you to HealthyPhases.',
      ]),
    },
    {
      id: 'not-ingested',
      title: 'A paper shows “not ingested”',
      body: p(`${ui('Not ingested yet')} means no run has read the paper yet. Uploading it, downloading it from PubMed or adding it to a collection does not; the first run that includes it does.`)
        + list([
          `Run on a collection that holds it: ${page('collections', 'run', 'Run on this collection')}. Reading papers is the run’s first step, so the state changes as the run goes.`,
          `If a run that included it failed, its page says why: ${page('faq', 'run-failed', 'A run failed')}.`,
          `If its page in Results says ${ui('Text could not be read')}, the PDF holds no text that can be read, such as a scan of printed pages.`,
        ]),
    },
    {
      id: 'run-failed',
      title: 'A run failed, or is stuck as pending',
      body: p(`<strong>Pending.</strong> The ${term('orchestrator')} looks for queued runs every 30 seconds and starts each one it finds, so a run should leave ${ui('pending')} within a minute. If it stays pending for several minutes, the orchestrator is not running: contact the person who invited you. Don’t request the same run again; the queued one starts once the orchestrator is back.`)
        + p(`<strong>Running for a long time.</strong> That is normal for a large collection: each chunk goes through each prompt. Its page refreshes every 10 seconds.`)
        + p(`<strong>Failed.</strong> Open the run: its error says why, for example a paper that could not be read or found. Everything finished before it stopped is kept: papers read, chunks made, and the findings already stored. A failed run is not retried on its own. Fix what the error names, then request the same run again: it skips every chunk that already succeeded with that prompt version and model, findings or none, and does the rest.`)
        + p(`<strong>Succeeded, with failed chunks.</strong> The run’s page counts them, and the paper’s page shows each error. Running again tries only those chunks.`),
    },
    {
      id: 'no-results',
      title: 'Why does a paper have no results?',
      body: list([
        `No run has included it yet: ${ui('What ran on this paper')} is empty. Run on a collection that holds it.`,
        'Its run is still pending or running. Results shows findings once the run has stored them, and Search once the run has finished.',
        `Its chunks failed: the paper’s page shows the error for each one. See ${page('faq', 'run-failed', 'A run failed')}.`,
        `The prompt found nothing: the page says the version and model ran on the paper and found nothing. That is an answer, not a fault: the paper may not discuss what the prompt looks for. Try it on a chunk you expect to give findings, in ${page('prompts', 'try-it', 'Try it')}.`,
        `A filter is on: in Results, a prompt or model filter counts only its own findings. ${ui('Clear filters')} shows everything.`,
      ]),
    },
    {
      id: 'older-version',
      title: 'Where did the results from an older prompt version go?',
      body: p('Nowhere: each version keeps its own findings. Saving a new version adds one; it replaces nothing, and a run with the new version leaves the old findings as they are.')
        + list([
          `On a paper’s page, choose the older version in ${ui('Prompt version and model')}, or put the two side by side in ${page('results', 'compare', 'Compare two versions or models')}.`,
          `${page('prompts', 'versions', 'Versions')} shows how many findings each version made and which runs used it.`,
          `In Search, a prompt filter covers every version of that prompt; ${ui('View extraction prompt')} shows which one made each match.`,
        ]),
    },
    {
      id: 'cannot-save-version',
      title: 'Why can’t I save a new version of this prompt?',
      body: p(`Only a prompt’s ${term('owner')} saves new versions of it. When ${ui('Save as new version')} is disabled, the line under the editor says why:`)
        + list([
          `It is a ${term('shared', 'shared')} prompt, such as a ${page('prompts', 'built-in', 'built-in')} one. Shared prompts are read-only for everyone.`,
          'It belongs to someone else.',
          'You typed a name someone else already has. Choose another name.',
        ])
        + p(`Use ${ui('Duplicate prompt')}: it copies the open prompt under a new name, which is yours. Change the copy and save it. The original and its results stay as they are, and you can still ${ui('Try it')} or use it in a run. See ${page('prompts', 'owners', 'Yours, shared and others’ prompts')}.`),
    },
    {
      id: 'no-term-run',
      title: 'Why does Terms show no run?',
      body: p(`${ui('Run')} lists the term clustering runs made so far. A run needs the conditional statements (“If X, then Y.”) of a collection, so the pipeline must first run the conditional statement prompt on that collection: see ${page('collections', 'run', 'Run on this collection')}. Then start a term clustering run with ${page('terms', 'start-a-run', 'Start a clustering run')}. It takes about half an hour, and appears in ${ui('Run')} when it succeeds.`),
    },
    {
      id: 'upload-pdfs',
      title: 'How do I upload my own PDFs?',
      body: numbered([
        `Open a collection in ${go('#/collections', 'Collections')}, or start one with ${ui('New collection')}.`,
        `Under ${ui('Add papers')}, choose your PDF files (up to 25 MiB each), then ${ui('Upload PDFs')}. Each file says whether it was uploaded. Sending the same file again is safe.`,
        `Uploading does not start a run. Choose ${ui('Run on this collection')} to read them and extract their findings.`,
      ]) + p(`To put PDFs in a storage folder instead, use ${ui('Upload PDFs to a folder')} in the storage folders panel at the foot of Collections. The Assistant cannot upload files.`),
    },
  ],
};

// In the order the help lists them. Getting started is the index's own content.
export const TOPICS = [gettingStarted, overview, library, collections, prompts, runs, results, search, terms, glossary, assistant, faq];

export const INDEX_TOPIC = gettingStarted.id;

export function findTopic(id) {
  return TOPICS.find((topic) => topic.id === id);
}

// The help page of each sidebar section.
export const SECTION_TOPICS = Object.fromEntries(TOPICS.filter((t) => t.section).map((t) => [t.section, t.id]));
