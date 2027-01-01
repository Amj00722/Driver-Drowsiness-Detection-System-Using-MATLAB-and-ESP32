clc;
clear;
close all;

% Connect camera
cam = webcam;

% Create face detector
faceDetector = vision.CascadeObjectDetector();

figure('Name','Face Detection');

while true

    % Capture frame
    frame = snapshot(cam);

    % Detect face
    bbox = step(faceDetector, frame);

    % Display frame
    imshow(frame);
    hold on;

    % Draw bounding boxes
    for k = 1:size(bbox,1)

        rectangle( ...
            'Position', bbox(k,:), ...
            'EdgeColor','g', ...
            'LineWidth',2);

    end

    hold off;
    title('Face Detection');

    drawnow;

    % Press q to stop
    key = get(gcf,'CurrentCharacter');

    if key == 'q'
        break;
    end

end

clear cam;
close all;