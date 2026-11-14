"""Map frozen per-image hotspot masks onto full-prompt visual positions."""


def hotspot_positions(visual_positions, images, condition):
    if len(visual_positions) != len(set(visual_positions)) or visual_positions != sorted(visual_positions):
        raise ValueError('Visual positions must be unique and ordered')
    if sum(image['tokens'] for image in images) != len(visual_positions):
        raise ValueError('Visual token count does not match image masks')
    positions, checks, offset = [], [], 0
    for j, image in enumerate(images):
        n = image['tokens']
        indices = image['masks'][condition]
        if len(indices) != len(set(indices)) or any(i < 0 or i >= n for i in indices):
            raise ValueError('Invalid per-image selection')
        selected = [visual_positions[offset+i] for i in indices]
        positions.extend(selected)
        checks.append(dict(image_index=j, tokens=n, selected_indices=indices,
                           sequence_positions=selected, selected=len(indices)))
        offset += n
    return positions, checks
