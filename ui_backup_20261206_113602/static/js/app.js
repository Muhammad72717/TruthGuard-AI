
const titleInput = document.getElementById('title');
const articleInput = document.getElementById('article');
const button = document.getElementById('analyse');

const el = id => document.getElementById(id);

[titleInput, articleInput].forEach(e =>
    e.addEventListener('input', () => {
        el('char-count').textContent =
            (titleInput.value.length + articleInput.value.length)
            + ' characters';
    })
);

button.addEventListener('click', async () => {

    el('error').classList.add('hidden');
    button.disabled = true;
    button.textContent = 'Analysing...';

    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                title: titleInput.value,
                text: articleInput.value
            })
        });

        const d = await response.json();

        if (!response.ok) {
            throw new Error(d.error || 'Analysis failed');
        }

        el('empty').classList.add('hidden');
        el('results').classList.remove('hidden');

        el('prediction').textContent = d.label;
        el('score').textContent = d.model_score + '%';

        for (const c of ['real', 'fake']) {
            el(c + '-score').textContent =
                d['probability_' + c] + '%';

            el(c + '-bar').style.width =
                d['probability_' + c] + '%';
        }

        el('result-banner').classList.toggle(
            'fake-result',
            d.label === 'FAKE'
        );

        // Contextual token explanations

        el('tokens').replaceChildren();

        for (const t of d.token_impacts) {
            const s = document.createElement('span');
            s.className = 'token';

            s.textContent =
                t.word + ' (' +
                (t.impact >= 0 ? '+' : '') +
                (t.impact * 100).toFixed(2) +
                ' pp REAL)';

            el('tokens').append(s);
        }

        // Linguistic feature explanations

        el('features').replaceChildren();

        for (const f of d.features) {
            const row = document.createElement('div');
            row.className = 'feature';

            row.textContent =
                f.name.replaceAll('_', ' ') +
                ': ' + f.value +
                ' | FAKE impact: ' +
                (f.impact >= 0 ? '+' : '') +
                f.impact + ' pp';

            el('features').append(row);
        }

        // Decision-level fusion explanations

        let fusion = el('fusion-details');

        if (!fusion) {
            fusion = document.createElement('div');
            fusion.id = 'fusion-details';
            fusion.className = 'explain-section';
            el('warning').before(fusion);
        }

        fusion.replaceChildren();

        const h = document.createElement('h3');
        h.textContent = 'Decision fusion contributions';
        fusion.append(h);

        for (const [k, v] of Object.entries(d.fusion)) {
            const p = document.createElement('p');

            p.textContent =
                k.replaceAll('_', ' ') + ': ' + v;

            fusion.append(p);
        }

        el('warning').textContent = d.warning;

    } catch (e) {

        el('results').classList.add('hidden');
        el('empty').classList.remove('hidden');
        el('error').textContent = e.message;
        el('error').classList.remove('hidden');

    } finally {

        button.disabled = false;
        button.textContent = 'Analyse article';

    }
});
