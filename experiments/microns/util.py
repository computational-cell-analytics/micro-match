
def instance_to_foreground(labels):
    labels[labels > 0] = 1
    return labels
