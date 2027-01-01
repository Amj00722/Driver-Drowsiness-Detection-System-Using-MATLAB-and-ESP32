function [blinkCount, eyeClosed] = detectBlink( ...
    eyeRatio, threshold, previousClosed, blinkCount)

% Check whether eyes are closed
eyeClosed = eyeRatio < threshold;

% Detect transition:
% open -> closed -> open

if previousClosed && ~eyeClosed

    blinkCount = blinkCount + 1;

end

end