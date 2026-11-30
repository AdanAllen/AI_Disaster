(function() {
    'use strict';

    const VALID_STATUSES = new Set(['done', 'already_done', 'not_now']);
    const COMPLETED_STATUSES = new Set(['done', 'already_done']);
    const STATUS_MESSAGES = {
        done: 'Marked done. Nice work—one useful preparedness step is complete.',
        already_done: 'Marked already done. This preparedness step is in place.',
        not_now: 'Saved as not now. You can return to this action when you are ready.'
    };

    document.addEventListener('DOMContentLoaded', function() {
        const planner = document.querySelector('[data-first-action-planner]');
        const printButton = document.querySelector('[data-print-action-plan]');

        if (printButton) {
            printButton.addEventListener('click', function() {
                window.print();
            });
        }
        const followUp = document.querySelector('details.sr-follow-up-actions');
        if (followUp) {
            let wasOpen = followUp.open;
            window.addEventListener('beforeprint', () => {
                wasOpen = followUp.open;
                followUp.open = true;
            });
            window.addEventListener('afterprint', () => {
                followUp.open = wasOpen;
            });
        }

        if (!planner) {
            return;
        }

        const actionId = planner.dataset.actionId;
        const storageKey = planner.dataset.storageKey;
        const radios = Array.from(planner.querySelectorAll('input[name="first-action-status"]'));
        const resetButton = planner.querySelector('[data-action-reset]');
        const statusMessage = planner.querySelector('#first-action-progress-status');
        let storageAvailable = true;
        let savedProgress = {};

        try {
            const parsedProgress = JSON.parse(window.localStorage.getItem(storageKey) || '{}');
            if (parsedProgress && typeof parsedProgress === 'object' && !Array.isArray(parsedProgress)) {
                savedProgress = parsedProgress;
            }
        } catch (_error) {
            storageAvailable = false;
        }

        function currentStatus() {
            const status = savedProgress[actionId];
            return VALID_STATUSES.has(status) ? status : '';
        }

        function saveProgress() {
            try {
                if (Object.keys(savedProgress).length) {
                    window.localStorage.setItem(storageKey, JSON.stringify(savedProgress));
                } else {
                    window.localStorage.removeItem(storageKey);
                }
                storageAvailable = true;
                return true;
            } catch (_error) {
                storageAvailable = false;
                return false;
            }
        }

        function render(status, messageOverride) {
            radios.forEach(function(radio) {
                radio.checked = radio.value === status;
            });
            planner.dataset.progressStatus = status || 'not_set';
            resetButton.hidden = !status;

            if (messageOverride) {
                statusMessage.textContent = messageOverride;
            } else if (status) {
                statusMessage.textContent = STATUS_MESSAGES[status];
            } else if (!storageAvailable) {
                statusMessage.textContent = 'Browser storage is unavailable. You can still use and print this plan, but progress will not persist.';
            } else {
                statusMessage.textContent = 'No progress saved for this action.';
            }
        }

        radios.forEach(function(radio) {
            radio.addEventListener('change', function() {
                if (!radio.checked || !VALID_STATUSES.has(radio.value)) {
                    return;
                }

                const previousStatus = currentStatus();
                savedProgress[actionId] = radio.value;
                const didPersist = saveProgress();
                render(
                    radio.value,
                    didPersist ? '' : `${STATUS_MESSAGES[radio.value]} Progress could not be saved in this browser.`
                );

                if (
                    COMPLETED_STATUSES.has(radio.value)
                    && !COMPLETED_STATUSES.has(previousStatus)
                    && window.trackStayReadyEvent
                ) {
                    window.trackStayReadyEvent('action_completed', {
                        page: 'risk_summary',
                        status: radio.value,
                        action_id: actionId
                    });
                }
            });
        });

        resetButton.addEventListener('click', function() {
            delete savedProgress[actionId];
            const didPersist = saveProgress();
            render('', didPersist ? 'Saved progress cleared for this action.' : 'Progress cleared for this visit. Browser storage remains unavailable.');
            radios[0]?.focus();
        });

        render(currentStatus());
    });
})();
